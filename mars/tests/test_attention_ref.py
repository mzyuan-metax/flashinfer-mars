"""Track-1 (torch reference) + dump support for flashinfer-mars verification.

Single-case mode (spawned by run_suite.py for trap isolation):
    python test_attention_ref.py --case <case_id> [--dump <dir>]

Prints one line:  RESULT <case_id> PASS|FAIL <max_diff=...> [notes]
With --dump, saves output tensors to <dir>/<case_id>__<name>.pt for the
vendor-oracle comparison track.
"""

import argparse
import math
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fi_testlib as L  # noqa: E402

import flashinfer  # noqa: E402


def case_decode(flashinfer, cid, **kw):
    dump = kw.pop("dump", None)
    o, meta = L.decode_case(flashinfer, **kw)
    if dump:
        L.dump_tensor(dump, cid, "out", o)
    return meta


def case_prefill_ragged(flashinfer, cid, **kw):
    dump = kw.pop("dump", None)
    o, meta = L.prefill_ragged_case(flashinfer, **kw)
    if dump:
        L.dump_tensor(dump, cid, "out", o)
    return meta


def case_prefill_paged(flashinfer, cid, **kw):
    dump = kw.pop("dump", None)
    o, meta = L.prefill_paged_case(flashinfer, **kw)
    if dump:
        L.dump_tensor(dump, cid, "out", o)
    return meta


def case_mla(flashinfer, cid, **kw):
    dump = kw.pop("dump", None)
    o, meta = L.mla_case(flashinfer, **kw)
    if dump:
        L.dump_tensor(dump, cid, "out", o)
    return meta


def case_gdn_chunk_sanity(flashinfer, cid, **kw):
    import os
    backend = kw.pop("backend", None)
    if backend:
        os.environ["FLASHINFER_GDN_PREFILL_BACKEND"] = backend
    torch.manual_seed(0)
    T, Hq, Hk, K = 128, 4, 4, 128  # GDN prefill requires head_size=128
    q = (torch.randn(T, Hq, K) * 0.3).to(torch.float16).to(L.DEV)
    k = (torch.randn(T, Hk, K) * 0.3).to(torch.float16).to(L.DEV)
    v = (torch.randn(T, Hk, K) * 0.3).to(torch.float16).to(L.DEV)
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous()
    g = -torch.rand(T, max(Hq, Hk), device=L.DEV) * 0.1  # log-decay, fp32
    beta = torch.rand(T, max(Hq, Hk), device=L.DEV) * 0.5 + 0.25
    cu_seqlens = torch.tensor([0, T], dtype=torch.int64, device=L.DEV)  # fi backend: int64
    o = flashinfer.chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, scale=K ** -0.5, cu_seqlens=cu_seqlens
    )
    torch.cuda.synchronize()
    meta = {"finite": bool(o.isfinite().all()), "shape": tuple(o.shape), "tol": None,
            "max_diff": 0.0}
    if kw.get("dump"):
        L.dump_tensor(kw["dump"], cid, "out", o)
    return meta


def case_gdn_decode_sanity(flashinfer, cid, **kw):
    torch.manual_seed(0)
    B, H, HV, K, V = 2, 4, 4, 128, 128  # GDN decode requires K=128
    dt = torch.float16
    q = (torch.randn(B, 1, H, K) * 0.3).to(dt).to(L.DEV).contiguous()
    k = (torch.randn(B, 1, H, K) * 0.3).to(dt).to(L.DEV).contiguous()
    v = (torch.randn(B, 1, HV, V) * 0.3).to(dt).to(L.DEV).contiguous()
    state = (torch.randn(B, HV, K, V) * 0.1).to(L.DEV).contiguous()
    state0 = state.clone()
    A_log = (-torch.rand(HV) * 0.1).to(L.DEV)
    a = (torch.randn(B, 1, HV) * 0.1).to(dt).to(L.DEV).contiguous()
    dt_bias = (torch.randn(HV) * 0.1).to(L.DEV)
    b = (torch.rand(B, 1, HV) * 0.5 + 0.25).to(dt).to(L.DEV).contiguous()
    r = flashinfer.gated_delta_rule_decode(
        q, k, v, state, A_log, a, dt_bias, b, scale=K ** -0.5
    )
    out = r[0] if isinstance(r, tuple) else r
    torch.cuda.synchronize()
    meta = {"finite": bool(out.isfinite().all()),
            "state_updated": bool(not torch.equal(state, state0)),
            "tol": None, "max_diff": 0.0}
    if kw.get("dump"):
        L.dump_tensor(kw["dump"], cid, "out", out)
    return meta


def case_func(flashinfer, cid, **kw):
    """Functional module numerics; returns meta with max_diff."""
    dev = L.DEV
    if cid == "act_silu":
        torch.manual_seed(10)
        x = (torch.randn(16, 32) * 0.5).to(torch.float16).to(dev)
        got = flashinfer.silu_and_mul(x)
        ref = F.silu(x[:, :16].float()) * x[:, 16:].float()
        md = float((got.float() - ref).abs().max())
        if kw.get("dump"):
            L.dump_tensor(kw["dump"], cid, "out", got)
        return {"max_diff": md, "tol": 2e-2, "finite": bool(got.isfinite().all())}
    if cid == "act_gelu":
        torch.manual_seed(11)
        x = (torch.randn(16, 32) * 0.5).to(torch.float16).to(dev)
        got = flashinfer.gelu_and_mul(x)
        ref = F.gelu(x[:, :16].float()) * x[:, 16:].float()
        md = float((got.float() - ref).abs().max())
        return {"max_diff": md, "tol": 2e-2, "finite": bool(got.isfinite().all())}
    if cid == "act_gelu_tanh":
        torch.manual_seed(12)
        x = (torch.randn(16, 32) * 0.5).to(torch.float16).to(dev)
        got = flashinfer.gelu_tanh_and_mul(x)
        ref = F.gelu(x[:, :16].float(), approximate="tanh") * x[:, 16:].float()
        md = float((got.float() - ref).abs().max())
        return {"max_diff": md, "tol": 2e-2, "finite": bool(got.isfinite().all())}
    if cid == "norm_rms_bf16":
        torch.manual_seed(1)
        x = torch.randn(8, 64).to(torch.bfloat16).to(dev)
        w = (torch.rand(64) + 0.5).to(torch.bfloat16).to(dev)
        got = flashinfer.rmsnorm(x, w, 1e-5)
        xf = x.float()
        ref = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * w.float()
        md = float((got.float() - ref).abs().max())
        if kw.get("dump"):
            L.dump_tensor(kw["dump"], cid, "out", got)
        return {"max_diff": md, "tol": 3e-2, "finite": bool(got.isfinite().all())}
    if cid == "norm_fused_add_bf16":
        torch.manual_seed(2)
        x = torch.randn(8, 64).to(torch.bfloat16).to(dev)
        r = torch.randn(8, 64).to(torch.bfloat16).to(dev)
        w = (torch.rand(64) + 0.5).to(torch.bfloat16).to(dev)
        xin = (x.float() + r.float())
        flashinfer.fused_add_rmsnorm(x, r, w, 1e-5)
        torch.cuda.synchronize()
        ref = xin * torch.rsqrt(xin.pow(2).mean(-1, keepdim=True) + 1e-5) * w.float()
        md = float((x.float() - ref).abs().max())
        return {"max_diff": md, "tol": 3e-2, "finite": bool(x.isfinite().all())}
    if cid == "norm_gemma_bf16":
        torch.manual_seed(3)
        x = torch.randn(8, 64).to(torch.bfloat16).to(dev)
        w = (torch.rand(64) + 0.5).to(torch.bfloat16).to(dev)
        got = flashinfer.gemma_rmsnorm(x, w, 1e-5)
        xf = x.float()
        ref = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * (1 + w.float())
        md = float((got.float() - ref).abs().max())
        return {"max_diff": md, "tol": 3e-2, "finite": bool(got.isfinite().all())}
    if cid == "rope_cos_sin":
        torch.manual_seed(4)
        nnz, HQ, HK, HS = 16, 8, 8, 128
        query = (torch.randn(nnz, HQ * HS) * 0.5).to(torch.float16).to(dev).contiguous()
        key = (torch.randn(nnz, HK * HS) * 0.5).to(torch.float16).to(dev).contiguous()
        positions = torch.arange(nnz, device=dev)
        cos = (torch.randn(nnz, HS // 2) * 0.2 + 1.0)
        sin = (torch.randn(nnz, HS // 2) * 0.3)
        cos_sin_cache = torch.cat([cos, sin], dim=-1).to(torch.float32).to(dev)
        q_out, k_out = flashinfer.apply_rope_with_cos_sin_cache(
            positions, query, key, HS, cos_sin_cache, is_neox=True
        )
        torch.cuda.synchronize()
        # neo/x reference: rotate first/second halves with cos/sin
        rc = cos_sin_cache[:, : HS // 2].unsqueeze(1)   # cos [nnz,1,d/2]
        rs = cos_sin_cache[:, HS // 2:].unsqueeze(1)    # sin [nnz,1,d/2]
        def _ref(x, nh):
            x = x.float().view(nnz, nh, HS)
            x1, x2 = x[..., : HS // 2], x[..., HS // 2 :]
            return torch.cat([x1 * rc - x2 * rs, x2 * rc + x1 * rs], dim=-1)
        md = max(float((q_out.float().view(nnz, HQ, HS) - _ref(query, HQ)).abs().max()),
                 float((k_out.float().view(nnz, HK, HS) - _ref(key, HK)).abs().max()))
        meta = {"finite": bool(q_out.isfinite().all() and k_out.isfinite().all()),
                "tol": 2e-2, "max_diff": md}
        if kw.get("dump"):
            L.dump_tensor(kw["dump"], cid, "out", q_out)
        return meta
    if cid == "packbits_roundtrip":
        torch.manual_seed(5)
        x = torch.randint(0, 2, (1024,), device=dev, dtype=torch.bool)
        p = flashinfer.packbits(x, "big")
        torch.cuda.synchronize()
        # manual unpack (big endian)
        bits = torch.tensor(
            [(p[i // 8].item() >> (7 - i % 8)) & 1 for i in range(1024)],
            dtype=torch.bool, device=dev,
        )
        md = 0.0 if bool(torch.equal(bits, x)) else 1.0
        return {"max_diff": md, "tol": 0.0, "finite": True}
    if cid == "merge_states":
        torch.manual_seed(6)
        # merge_states(v, s): v=[S, num_states, H, D], s=[S, num_states, H]
        # NOTE: s is LOG2-base LSE (verified by probe: weights = 2**s)
        S, NS, Hh, Dd = 4, 2, 8, 64
        v = (torch.randn(S, NS, Hh, Dd) * 0.5).to(torch.float16).to(dev).contiguous()
        s = torch.randn(S, NS, Hh, device=dev) * 0.5 + 3.0
        om, lm = flashinfer.merge_states(v, s)
        torch.cuda.synchronize()
        m = s.max(dim=1, keepdim=True).values          # [S,1,H]
        w = torch.pow(2.0, s - m)                      # [S,NS,H] log2-base
        ref_o = (w.unsqueeze(-1) * v.float()).sum(1) / w.sum(1, keepdim=True).unsqueeze(-1)
        md = float((om.float() - ref_o).abs().max())
        ref_lse = (m + torch.log2(w.sum(1, keepdim=True))).squeeze(1)  # [S,H]
        base_log2_ok = float((lm.float() - ref_lse).abs().max()) < 2e-2
        ref_ln = ref_lse * math.log(2)
        base_ln_ok = float((lm.float() - ref_ln).abs().max()) < 2e-2
        meta = {"max_diff": md, "tol": 2e-2, "finite": bool(om.isfinite().all() and lm.isfinite().all()),
                "lse_base": "ln" if base_ln_ok else ("log2" if base_log2_ok else "unknown")}
        if kw.get("dump"):
            L.dump_tensor(kw["dump"], cid, "out", om)
            L.dump_tensor(kw["dump"], cid, "lse", lm)
        return meta
    if cid == "sampling_topk_renorm":
        torch.manual_seed(7)
        probs = torch.softmax(torch.randn(32, 64, device=dev), -1)
        got = flashinfer.top_k_renorm_probs(probs.clone(), 10)
        torch.cuda.synchronize()
        mask = torch.zeros_like(probs)
        mask.scatter_(1, probs.topk(10, dim=1).indices, 1.0)
        ref = probs * mask
        ref = ref / ref.sum(-1, keepdim=True)
        md = float((got.float() - ref).abs().max())
        return {"max_diff": md, "tol": 1e-5, "finite": bool(got.isfinite().all())}
    if cid == "sampling_topp_renorm":
        torch.manual_seed(8)
        probs = torch.softmax(torch.randn(32, 64, device=dev), -1)
        got = flashinfer.top_p_renorm_probs(probs.clone(), 0.9)
        torch.cuda.synchronize()
        srt, idx = probs.sort(dim=-1, descending=True)
        cum = srt.cumsum(-1)
        keep = (cum - srt) < 0.9  # keep tokens until cumulative exceeds p (flashinfer semantics)
        keep[:, 0] = True
        mask = torch.zeros_like(probs)
        mask.scatter_(1, idx, keep.to(mask.dtype))
        ref = probs * mask
        ref = ref / ref.sum(-1, keepdim=True)
        md = float((got.float() - ref).abs().max())
        return {"max_diff": md, "tol": 1e-4, "finite": bool(got.isfinite().all())}
    raise ValueError(f"unknown functional case {cid}")


CASES = {}


def _reg(cid, fn, **kw):
    CASES[cid] = (fn, kw)


# ---- decode (torch reference) ----
_reg("dec_f16_hd128_b1_full", case_decode, dtype=torch.float16, head_dim_qk=128, head_dim_vo=128, seq_lens=[16])
_reg("dec_f16_hd128_b4_full", case_decode, dtype=torch.float16, head_dim_qk=128, head_dim_vo=128, seq_lens=[16] * 4)
_reg("dec_bf16_hd128_b4_full", case_decode, dtype=torch.bfloat16, head_dim_qk=128, head_dim_vo=128, seq_lens=[16] * 4)
_reg("dec_f16_hd128_b4_partial", case_decode, dtype=torch.float16, head_dim_qk=128, head_dim_vo=128, seq_lens=[16, 32, 8, 48])
_reg("dec_f16_hd64_b2_full", case_decode, dtype=torch.float16, head_dim_qk=64, head_dim_vo=64, seq_lens=[16, 16])
_reg("dec_f16_hd256_b2_full", case_decode, dtype=torch.float16, head_dim_qk=256, head_dim_vo=256, seq_lens=[16, 16])
_reg("dec_bf16_hd128_b8_partial", case_decode, dtype=torch.bfloat16, head_dim_qk=128, head_dim_vo=128, seq_lens=[16, 24, 8, 48, 16, 32, 8, 64])
_reg("fp8_dec_e4m3_hd128", case_decode, dtype=torch.float16, head_dim_qk=128, head_dim_vo=128, seq_lens=[16, 16], fp8_kv=True)

# ---- prefill ragged (torch reference) ----
_reg("pre_f16_hd128_causal_b3", case_prefill_ragged, dtype=torch.float16, head_dim_qk=128, head_dim_vo=128, seq_lens=[96, 96, 96], causal=True)
_reg("pre_bf16_hd128_causal_b1", case_prefill_ragged, dtype=torch.bfloat16, head_dim_qk=128, head_dim_vo=128, seq_lens=[128], causal=True)
_reg("pre_f16_hd128_noncausal_b2", case_prefill_ragged, dtype=torch.float16, head_dim_qk=128, head_dim_vo=128, seq_lens=[64, 64], causal=False)
_reg("pre_f16_hd64_causal_b1", case_prefill_ragged, dtype=torch.float16, head_dim_qk=64, head_dim_vo=64, seq_lens=[64], causal=True)
_reg("pre_f16_hd256_causal_b1", case_prefill_ragged, dtype=torch.float16, head_dim_qk=256, head_dim_vo=256, seq_lens=[64], causal=True)
_reg("pre_f16_hd192v128_causal_b2", case_prefill_ragged, dtype=torch.float16, head_dim_qk=192, head_dim_vo=128, seq_lens=[64, 96], causal=True)
_reg("pre_f16_uneven_b3", case_prefill_ragged, dtype=torch.float16, head_dim_qk=128, head_dim_vo=128, seq_lens=[32, 64, 96], causal=True)

# ---- prefill paged (torch reference) ----
_reg("prep_f16_hd128_b2", case_prefill_paged, dtype=torch.float16, head_dim=128, seq_lens=[64, 64])
_reg("prep_bf16_hd128_b1_partial", case_prefill_paged, dtype=torch.bfloat16, head_dim=128, seq_lens=[100])

# ---- MLA (torch reference, best-effort layout) ----
_reg("mla_f16_b2", case_mla, dtype=torch.float16, seq_lens=[16, 32])
_reg("mla_bf16_b1", case_mla, dtype=torch.bfloat16, seq_lens=[20])

# ---- GDN (sanity + oracle) ----
_reg("gdn_chunk_f16_sanity", case_gdn_chunk_sanity)          # default backend (fla on cap<8.6)
_reg("gdn_chunk_fi_sanity", case_gdn_chunk_sanity, backend="fi")  # native fi backend
_reg("gdn_decode_f16_sanity", case_gdn_decode_sanity)        # native AOT decode kernel

# ---- functional ----
for _cid in ["act_silu", "act_gelu", "act_gelu_tanh", "norm_rms_bf16", "norm_fused_add_bf16",
             "norm_gemma_bf16", "rope_cos_sin", "packbits_roundtrip", "merge_states",
             "sampling_topk_renorm", "sampling_topp_renorm"]:
    _reg(_cid, case_func)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--dump", default=None)
    args = ap.parse_args()
    cid = args.case
    if cid not in CASES:
        print(f"RESULT {cid} ERROR unknown-case")
        sys.exit(2)
    fn, kw = CASES[cid]
    kw = dict(kw)
    if args.dump:
        kw["dump"] = args.dump
    try:
        meta = fn(flashinfer, cid, **kw)
    except Exception as e:
        msg = str(e).replace(chr(10), " ")[:200]
        if "fla is not installed" in msg:
            print(f"RESULT {cid} SKIP optional-dependency-missing: {msg[:120]}")
            sys.exit(2)
        print(f"RESULT {cid} ERROR {msg}")
        sys.exit(1)
    md = meta.get("max_diff")
    tol = meta.get("tol")
    finite = meta.get("finite", True)
    if tol is None:
        status = "PASS" if finite else "FAIL"
    else:
        status = "PASS" if (md is not None and md <= tol and finite) else "FAIL"
    extra = " ".join(f"{k}={v}" for k, v in meta.items() if k not in ("max_diff", "tol", "finite"))
    print(f"RESULT {cid} {status} max_diff={md} tol={tol} finite={finite} {extra}".rstrip())
    sys.exit(0 if status == "PASS" else 1)


if __name__ == "__main__":
    main()
