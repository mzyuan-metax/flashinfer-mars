"""Attention kernel benchmarks for flashinfer-mars (SDK same-caliber baseline).

Baseline policy (mars-hpcc-github §6A.15): the first baseline is the Mars SDK
ecosystem operator library at the same shape/dtype/precision — here FA2
(flash_attn 2.6.3, mars build), which the flash-attention-mars project
verified to be HCFLASH-equivalent (same-process controlled ratio 1.001x at
d=128; HCFLASH itself is libhcFlashAttn.so in the SDK). torch SDPA is a
cross-caliber reference only. The baseline is NOT a ceiling: results feed the
optimization ledger (mars/PERF.md).

Cases:
  decode  — BatchDecodeWithPagedKVCacheWrapper (paged KV, PS=16) vs
            flash_attn_with_kvcache (paged), B x H x hd128, kv lens
            {512, 2048, 8192}, fp16.
  prefill — BatchPrefillWithRaggedKVCacheWrapper (causal) vs
            flash_attn_varlen_func, seq lens {1024, 4096, 8192},
            fp16 + bf16, hd128.

Metrics: median of N timed iterations (after warmup), TFLOPS, speedup vs
baseline, and a numerical spot-check vs the fp32 SDPA reference.

Usage (real machine, GPU1):
    CUDA_VISIBLE_DEVICES=1 python mars/benchmarks/bench_attention.py \
        [--quick] [--json-out mars/benchmarks/data/bench_attention.json]

Output: JSON with per-case timings + a console table. Raw JSON is the
recorded evidence (mars/PERF.md cites it).
"""

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

DEV = "cuda"
H, D, PS = 8, 128, 16


def tflops_decode(b, s_kv, h=H, d=D):
    # QK^T + PV, single query token per request
    return 4.0 * b * h * s_kv * d


def tflops_prefill(total_q, total_kv, h=H, d=D, causal=True):
    flops = 4.0 * total_q * total_kv * h * d
    return flops * 0.5 if causal else flops


def time_fn(fn, iters, warmup):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    ts = sorted(starts[i].elapsed_time(ends[i]) for i in range(iters))
    return ts[len(ts) // 2]  # median ms


def build_paged(seq_lens, seed=0):
    """Paged KV cache + flashinfer plan inputs + flash_attn page table."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    pages_per = [(s + PS - 1) // PS for s in seq_lens]
    n_pages = sum(pages_per)
    k = (torch.randn(n_pages, PS, H, D, generator=g) * 0.5).to(torch.float16).to(DEV).contiguous()
    v = (torch.randn(n_pages, PS, H, D, generator=g) * 0.5).to(torch.float16).to(DEV).contiguous()
    indptr, indices, lastlen = [0], [], []
    pg = 0
    max_pages = max(pages_per)
    page_table = torch.zeros(len(seq_lens), max_pages, dtype=torch.int32, device=DEV)
    for b, s in enumerate(seq_lens):
        for p in range(pages_per[b]):
            indices.append(pg + p)
            page_table[b, p] = pg + p
        pg += pages_per[b]
        indptr.append(indptr[-1] + pages_per[b])
        lastlen.append((s - 1) % PS + 1)
    t = lambda x, dt: torch.tensor(x, dtype=dt, device=DEV)  # noqa: E731
    fi_in = dict(
        indptr=t(indptr, torch.int32), indices=t(indices, torch.int32),
        lastlen=t(lastlen, torch.int32),
    )
    fa_in = dict(
        page_table=page_table,
        cache_seqlens=t(seq_lens, torch.int32),
    )
    return k, v, fi_in, fa_in


def case_decode(seq_lens, iters, warmup):
    import flashinfer
    from flash_attn import flash_attn_with_kvcache

    B = len(seq_lens)
    torch.manual_seed(0)
    q = (torch.randn(B, H, D, generator=torch.Generator(device="cpu").manual_seed(0)) * 0.5)
    q = q.to(torch.float16).to(DEV).contiguous()
    k, v, fi_in, fa_in = build_paged(seq_lens)
    sm = 1.0 / math.sqrt(D)

    ws = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
    w.plan(fi_in["indptr"], fi_in["indices"], fi_in["lastlen"], H, H, D, PS,
           q_data_type=torch.float16, kv_data_type=torch.float16, sm_scale=sm)
    fi_out = w.run(q, (k, v))

    def fi_call():
        return w.run(q, (k, v))

    def fa_call():
        return flash_attn_with_kvcache(
            # FA2 2.6.3 paged KV-cache API: q [B, S_q, H, D], block_table
            # [B, max_blocks], cache_seqlens [B].
            q.unsqueeze(1), k, v, cache_seqlens=fa_in["cache_seqlens"],
            block_table=fa_in["page_table"], softmax_scale=sm, causal=False,
        )

    # numerical spot-check (fp32 SDPA reference, first request)
    s = seq_lens[0]
    toks = torch.tensor([fa_in["page_table"][0, t // PS].item() for t in range(s)],
                        device=DEV)
    offs = torch.arange(s, device=DEV) % PS
    ks, vs = k[toks, offs].float(), v[toks, offs].float()
    ref = F.scaled_dot_product_attention(
        q[0].float().unsqueeze(0).unsqueeze(0),
        ks[:, :].unsqueeze(0), vs[:, :].unsqueeze(0), scale=sm)[0, 0]
    md = float((fi_out.float()[0] - ref).abs().max())

    t_fi = time_fn(fi_call, iters, warmup)
    t_fa = time_fn(fa_call, iters, warmup)
    fl = tflops_decode(B, sum(seq_lens) // B)  # avg kv len basis
    return {
        "case": f"decode_b{B}_hd{D}_kv{'+'.join(map(str, seq_lens))}",
        "fi_ms": round(t_fi, 4), "fa_ms": round(t_fa, 4),
        "fi_tflops": round(fl / (t_fi * 1e-3) / 1e12, 2),
        "fa_tflops": round(fl / (t_fa * 1e-3) / 1e12, 2),
        "speedup_vs_fa": round(t_fa / t_fi, 3),
        "max_diff_vs_sdpa": round(md, 6),
    }


def case_prefill(seq_lens, dtype, causal, iters, warmup):
    import flashinfer
    from flash_attn import flash_attn_varlen_func

    B = len(seq_lens)
    total = sum(seq_lens)
    g = torch.Generator(device="cpu").manual_seed(0)
    q = (torch.randn(total, H, D, generator=g) * 0.5).to(dtype).to(DEV).contiguous()
    k = (torch.randn(total, H, D, generator=g) * 0.5).to(dtype).to(DEV).contiguous()
    v = (torch.randn(total, H, D, generator=g) * 0.5).to(dtype).to(DEV).contiguous()
    sm = 1.0 / math.sqrt(D)
    qo_indptr = torch.tensor([0] + list(torch.cumsum(torch.tensor(seq_lens), 0)),
                             dtype=torch.int32, device=DEV)

    ws = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD")
    w.plan(qo_indptr, qo_indptr, H, H, D, D, causal=causal, sm_scale=sm,
           q_data_type=dtype, kv_data_type=dtype)

    def fi_call():
        return w.run(q, k, v)

    def fa_call():
        return flash_attn_varlen_func(
            q, k, v, cu_seqlens_q=qo_indptr, cu_seqlens_k=qo_indptr,
            max_seqlen_q=max(seq_lens), max_seqlen_k=max(seq_lens),
            causal=causal, softmax_scale=sm,
        )

    fi_out = fi_call()
    torch.cuda.synchronize()
    # numerical spot-check vs fp32 SDPA (first request, causal)
    s = seq_lens[0]
    ref = F.scaled_dot_product_attention(
        q[:s].float().transpose(0, 1).unsqueeze(0),
        k[:s].float().transpose(0, 1).unsqueeze(0),
        v[:s].float().transpose(0, 1).unsqueeze(0),
        is_causal=causal, scale=sm)[0].transpose(0, 1)
    md = float((fi_out.float()[:s] - ref).abs().max())

    t_fi = time_fn(fi_call, iters, warmup)
    t_fa = time_fn(fa_call, iters, warmup)
    fl = tflops_prefill(total, total, causal=causal)
    return {
        "case": f"prefill_{'causal' if causal else 'full'}_{'.'.join(dtype_str(dtype))}_s{'+'.join(map(str, seq_lens))}",
        "fi_ms": round(t_fi, 4), "fa_ms": round(t_fa, 4),
        "fi_tflops": round(fl / (t_fi * 1e-3) / 1e12, 2),
        "fa_tflops": round(fl / (t_fa * 1e-3) / 1e12, 2),
        "speedup_vs_fa": round(t_fa / t_fi, 3),
        "max_diff_vs_sdpa": round(md, 6),
    }


def dtype_str(dt):
    return {torch.float16: ("fp16",), torch.bfloat16: ("bf16",)}.get(dt, ("f32",))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="reduced iters/shapes")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()
    iters, warmup = (5, 2) if args.quick else (20, 5)

    # device name is generalized to "Mars GPU" in all recorded artifacts
    # (model identifiers must not enter the repo; audit red line)
    print(f"torch {torch.__version__} | device Mars GPU")
    import flashinfer
    import flash_attn
    print(f"flashinfer {flashinfer.__version__} | flash_attn {flash_attn.__version__}")

    results = []
    # decode: uniform kv lens per batch
    for seq_lens in ([512] * 4, [2048] * 4, [8192] * 4, [512, 2048, 8192, 16384]):
        r = case_decode(seq_lens, iters, warmup)
        results.append(r)
        print(f"[decode ] {r['case']}: fi {r['fi_ms']}ms ({r['fi_tflops']} TF) "
              f"vs fa {r['fa_ms']}ms ({r['fa_tflops']} TF) speedup={r['speedup_vs_fa']} "
              f"diff={r['max_diff_vs_sdpa']}", flush=True)
    # prefill: causal fp16 + bf16, growing seq lens
    for dt in (torch.float16, torch.bfloat16):
        for seq_lens in ([1024], [4096], [8192], [1024, 4096, 8192]):
            r = case_prefill(seq_lens, dt, True, iters, warmup)
            results.append(r)
            print(f"[prefill] {r['case']}: fi {r['fi_ms']}ms ({r['fi_tflops']} TF) "
                  f"vs fa {r['fa_ms']}ms ({r['fa_tflops']} TF) speedup={r['speedup_vs_fa']} "
                  f"diff={r['max_diff_vs_sdpa']}", flush=True)

    out = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "torch": torch.__version__,
        "baseline": "flash_attn (FA2 mars build; HCFLASH-equivalent per flash-attention-mars)",
        "quick": args.quick,
        "iters": iters,
        "results": results,
    }
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out), exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(out, f, indent=2)
        print(f"json -> {args.json_out}")
    print("ALLDONE")


if __name__ == "__main__":
    main()
