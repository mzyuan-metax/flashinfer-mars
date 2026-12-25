"""Quantization/hardware gating probes for flashinfer-mars.

Each probe reports the OBSERVED behavior on the current hardware:
  gate=OK      - kernel runs and produces finite, plausible output
  gate=BROKEN  - kernel runs but output is NaN/garbage (hardware/kernel gap)
  gate=GATED   - cleanly rejected with an explicit error (policy gate)
  (TRAP cases die in-subprocess; run_suite.py reports CRASH/DEVICE-TRAP)

Single-case mode:  python test_quant_gating.py --case <case_id>
"""

import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

import flashinfer  # noqa: E402

DEV = "cuda"
H, D, PS = 8, 128, 16
SM = 1.0 / math.sqrt(D)


def _decode_fp8(flashinfer, dtype_kv, seed=0):
    torch.manual_seed(seed)
    q = (torch.randn(1, H, D) * 0.5).to(torch.float16).to(DEV)
    k = (torch.randn(2, PS, H, D) * 0.5).to(dtype_kv).to(DEV)
    v = (torch.randn(2, PS, H, D) * 0.5).to(dtype_kv).to(DEV)
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous()
    ws = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
    indptr = torch.tensor([0, 1], dtype=torch.int32, device=DEV)
    indices = torch.tensor([0], dtype=torch.int32, device=DEV)
    lastlen = torch.tensor([8], dtype=torch.int32, device=DEV)
    w.plan(indptr, indices, lastlen, H, H, D, PS,
           q_data_type=torch.float16, kv_data_type=dtype_kv, sm_scale=SM)
    o = w.run(q, (k, v))
    torch.cuda.synchronize()
    # reference on dequantized values
    offs = torch.arange(8, device=DEV) % PS
    tp = torch.tensor([t // PS for t in range(8)], device=DEV)
    ks, vs = k[tp, offs].float(), v[tp, offs].float()
    ref = torch.empty(H, D, dtype=torch.float32, device=DEV)
    for h in range(H):
        ref[h] = F.scaled_dot_product_attention(
            q[0, h].float().unsqueeze(0).unsqueeze(0),
            ks[:, h, :].unsqueeze(0), vs[:, h, :].unsqueeze(0), scale=SM)[0, 0]
    md = float((o.float()[0] - ref).abs().max())
    return o, md


def case_fp8_kv_decode(flashinfer):
    o, md = _decode_fp8(flashinfer, torch.float8_e4m3fn)
    ok = bool(o.isfinite().all()) and md < 0.05
    return f"gate={'OK' if ok else 'BROKEN'} max_diff_vs_dequant={md:.5f} (fp8_e4m3, JIT-compiled module)"


def case_fp8_kv_prefill(flashinfer):
    S = 32
    torch.manual_seed(0)
    q = (torch.randn(S, H, D) * 0.5).to(torch.float16).to(DEV)
    k = (torch.randn(S, H, D) * 0.5).to(torch.float8_e4m3fn).to(DEV)
    v = (torch.randn(S, H, D) * 0.5).to(torch.float8_e4m3fn).to(DEV)
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous()
    ws = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD")
    indptr = torch.tensor([0, S], dtype=torch.int32, device=DEV)
    w.plan(indptr, indptr, H, H, D, D, causal=True, sm_scale=SM,
           q_data_type=torch.float16, kv_data_type=torch.float8_e4m3fn)
    # NOTE: ragged wrapper run() takes no k_scale/v_scale (paged-only feature)
    o, lse = w.run(q, k, v, return_lse=True)
    torch.cuda.synchronize()
    ok = bool(o.isfinite().all())
    return f"gate={'OK' if ok else 'BROKEN'} finite={ok} (fp8_e4m3 ragged prefill)"


def case_fp8_kv_prefill_paged(flashinfer):
    S, PS_ = 32, 16
    torch.manual_seed(0)
    q = (torch.randn(S, H, D) * 0.5).to(torch.float16).to(DEV).contiguous()
    pages = (S + PS_ - 1) // PS_
    k_cache = (torch.randn(pages, PS_, H, D) * 0.5).to(torch.float8_e4m3fn).to(DEV).contiguous()
    v_cache = (torch.randn(pages, PS_, H, D) * 0.5).to(torch.float8_e4m3fn).to(DEV).contiguous()
    ws = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD")
    qo_indptr = torch.tensor([0, S], dtype=torch.int32, device=DEV)
    kv_indptr = torch.tensor([0, pages], dtype=torch.int32, device=DEV)
    kv_indices = torch.arange(pages, dtype=torch.int32, device=DEV)
    lastlen = torch.tensor([((S - 1) % PS_) + 1], dtype=torch.int32, device=DEV)
    w.plan(qo_indptr, kv_indptr, kv_indices, lastlen, H, H, D, PS_, causal=False,
           sm_scale=SM, q_data_type=torch.float16, kv_data_type=torch.float8_e4m3fn)
    ks = 1.0; vs = 1.0  # float scalars (wrapper signature: Optional[float])
    o, lse = w.run(q, (k_cache, v_cache), k_scale=ks, v_scale=vs, return_lse=True)
    torch.cuda.synchronize()
    ok = bool(o.isfinite().all())
    return f"gate={'OK' if ok else 'BROKEN'} finite={ok} (fp8_e4m3 paged prefill, scales=1.0)"


def _moe(flashinfer, wdt, xdt=torch.float16, scales=None):
    M, E, K, N, topk = 16, 8, 128, 64, 2
    torch.manual_seed(0)
    x = (torch.randn(M, K) * 0.5).to(xdt).to(DEV)
    w1 = (torch.randn(E, K, 2 * N) * 0.1).to(wdt).to(DEV)
    w2 = (torch.randn(E, N, K) * 0.1).to(wdt).to(DEV)
    x = x.contiguous(); w1 = w1.contiguous(); w2 = w2.contiguous()
    scores = torch.softmax(torch.randn(M, E, device=DEV), -1)
    topw, topi = torch.topk(scores, topk, -1)
    out = torch.empty(M, K, dtype=torch.float16, device=DEV)
    flashinfer.cutlass_fused_moe(
        x, topi.to(torch.int32), topw.to(torch.float32), w1, w2,
        torch.float16, scales or [], output=out)
    torch.cuda.synchronize()
    # reference
    ref = torch.zeros(M, K, dtype=torch.float32, device=DEV)
    for m in range(M):
        for j in range(topk):
            e = topi[m, j].item(); sc = topw[m, j].item()
            g1 = (x[m].float().unsqueeze(0) @ w1[e].float())[0]
            gate = F.silu(g1[:N]); up = g1[N:]
            ref[m] += sc * ((gate * up) @ w2[e].float())
    finite = bool(out.isfinite().all())
    md = float((out.float() - ref).abs().max()) if finite else float("nan")
    return finite, md


def case_moe_fp16(flashinfer):
    try:
        finite, md = _moe(flashinfer, torch.float16)
    except Exception as e:
        return f"gate=GATED {str(e)[:120]}"
    return f"gate={'OK' if finite and md < 0.05 else 'BROKEN'} finite={finite} max_diff={md:.5f} (fp16 weights, sm80 path)"


def case_moe_fp8w(flashinfer):
    try:
        finite, md = _moe(flashinfer, torch.float8_e4m3fn,
                          scales=[torch.ones(1, device=DEV)] * 4)
    except Exception as e:
        return f"gate=GATED {str(e)[:120]}"
    return f"gate={'OK' if finite and md < 0.1 else 'BROKEN'} finite={finite} max_diff={md:.5f} (fp8_e4m3 weights)"


def case_moe_fp8_input(flashinfer):
    try:
        _moe(flashinfer, torch.float16, xdt=torch.float8_e4m3fn,
             scales=[torch.ones(1, device=DEV)] * 4)
        return "gate=BROKEN expected-rejection-but-ran"
    except NotImplementedError as e:
        return f"gate=GATED {str(e)[:140]}"
    except Exception as e:
        return f"gate=GATED(other) {str(e)[:140]}"


def case_packbits(flashinfer):
    x = torch.randint(0, 2, (1024,), device=DEV, dtype=torch.bool)
    p = flashinfer.packbits(x, "big")
    torch.cuda.synchronize()
    bits = torch.tensor([(p[i // 8].item() >> (7 - i % 8)) & 1 for i in range(1024)],
                        dtype=torch.bool, device=DEV)
    ok = bool(torch.equal(bits, x))
    return f"gate={'OK' if ok else 'BROKEN'} roundtrip={ok}"


def case_segment_packbits(flashinfer):
    x = torch.randint(0, 2, (64,), device=DEV, dtype=torch.bool)
    indptr = torch.tensor([0, 32, 64], dtype=torch.int32, device=DEV)
    out = flashinfer.segment_packbits(x, indptr, "big")
    torch.cuda.synchronize()
    ok = isinstance(out, tuple) and all(t.isfinite().all() if t.dtype.is_floating_point else True for t in out)
    return f"gate={'OK' if ok else 'BROKEN'} shapes={[tuple(t.shape) for t in out] if isinstance(out, tuple) else '-'}"


CASES = {
    "gate_fp8_kv_decode": case_fp8_kv_decode,
    "gate_fp8_kv_prefill": case_fp8_kv_prefill,
    "gate_fp8_kv_prefill_paged": case_fp8_kv_prefill_paged,
    "gate_moe_fp16": case_moe_fp16,
    "gate_moe_fp8w": case_moe_fp8w,
    "gate_moe_fp8_input": case_moe_fp8_input,
    "gate_packbits": case_packbits,
    "gate_segment_packbits": case_segment_packbits,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--dump", default=None, help="accepted for suite uniformity; unused")
    args = ap.parse_args()
    cid = args.case
    if cid not in CASES:
        print(f"RESULT {cid} ERROR unknown-case")
        sys.exit(2)
    try:
        detail = CASES[cid](flashinfer)
    except Exception as e:
        print(f"RESULT {cid} ERROR {str(e).replace(chr(10), ' ')[:200]}")
        sys.exit(1)
    print(f"RESULT {cid} PASS {detail}")
    sys.exit(0)


if __name__ == "__main__":
    main()
