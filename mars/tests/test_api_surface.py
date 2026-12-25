"""Public API surface probes for flashinfer-mars (function-API coverage).

Complements test_attention_ref.py (kernel-family numerics) with API-level
contracts for the remaining public surface: rope variants, norm variants,
cascade merge_state, page-cache append utilities, and speculative sampling.

Single-case mode (spawned by run_suite.py):
    python test_api_surface.py --case <case_id>
Prints one line:  RESULT <case_id> PASS|FAIL|SKIP <notes>
"""

import argparse
import math
import sys

import torch
import torch.nn.functional as F

DEV = "cuda"


def case_rope_varlen():
    """apply_rope vs apply_rope_inplace: same kernel, two entry points."""
    import flashinfer

    torch.manual_seed(0)
    # apply_rope contract: q/k ragged 3-D (nnz, num_heads, head_dim)
    nnz, HQ, HK, HS = 32, 8, 8, 128
    q = (torch.randn(nnz, HQ, HS) * 0.5).to(torch.float16).to(DEV).contiguous()
    k = (torch.randn(nnz, HK, HS) * 0.5).to(torch.float16).to(DEV).contiguous()
    # two segments: lengths 12 and 20
    indptr = torch.tensor([0, 12, 32], dtype=torch.int32, device=DEV)
    offsets = torch.tensor([0, 5], dtype=torch.int32, device=DEV)
    q1, k1 = flashinfer.apply_rope(q, k, indptr, offsets, HS, False, 1.0, 10000.0)
    q2, k2 = q.clone(), k.clone()
    flashinfer.apply_rope_inplace(q2, k2, indptr, offsets, HS, False, 1.0, 10000.0)
    torch.cuda.synchronize()
    ok = (bool(torch.equal(q1, q2)) and bool(torch.equal(k1, k2))
          and bool(q1.isfinite().all()) and bool(k1.isfinite().all()))
    md = max(float((q1.float() - q2.float()).abs().max()),
             float((k1.float() - k2.float()).abs().max()))
    return ("PASS" if ok else "FAIL"), f"out-of-place==in-place max_diff={md:.3g}"


def case_rope_llama31():
    """apply_llama31_rope vs its in-place variant + finiteness."""
    import flashinfer

    torch.manual_seed(1)
    nnz, HQ, HK, HS = 32, 8, 8, 128
    q = (torch.randn(nnz, HQ, HS) * 0.5).to(torch.float16).to(DEV).contiguous()
    k = (torch.randn(nnz, HK, HS) * 0.5).to(torch.float16).to(DEV).contiguous()
    indptr = torch.tensor([0, 32], dtype=torch.int32, device=DEV)
    offsets = torch.tensor([0], dtype=torch.int32, device=DEV)
    kw = dict(rotary_dim=HS, interleave=False, rope_scale=1.0, rope_theta=500000.0,
              low_freq_factor=1.0, high_freq_factor=4.0, old_context_len=8192)
    q1, k1 = flashinfer.apply_llama31_rope(q, k, indptr, offsets, **kw)
    q2, k2 = q.clone(), k.clone()
    flashinfer.apply_llama31_rope_inplace(q2, k2, indptr, offsets, **kw)
    torch.cuda.synchronize()
    ok = (bool(torch.equal(q1, q2)) and bool(torch.equal(k1, k2))
          and bool(q1.isfinite().all()))
    # informational: llama31 schedule may coincide with plain rope for short
    # positions (the extended-context frequency change mostly affects long
    # positions), so this is NOT a pass/fail criterion.
    q3, _ = flashinfer.apply_rope(q, k, indptr, offsets, HS, False, 1.0, 500000.0)
    differs = not bool(torch.equal(q1, q3))
    return ("PASS" if ok else "FAIL"), f"inplace==out max_diff ok={ok} diff-vs-plain-rope={differs}"


def case_norm_gemma_fused_add():
    """gemma_fused_add_rmsnorm: x += r then gemma-rmsnorm (in-place on x)."""
    import flashinfer

    torch.manual_seed(2)
    x = torch.randn(8, 64).to(torch.bfloat16).to(DEV)
    r = torch.randn(8, 64).to(torch.bfloat16).to(DEV)
    w = (torch.rand(64) + 0.5).to(torch.bfloat16).to(DEV)
    xin = x.float() + r.float()
    flashinfer.gemma_fused_add_rmsnorm(x, r, w, 1e-5)
    torch.cuda.synchronize()
    ref = xin * torch.rsqrt(xin.pow(2).mean(-1, keepdim=True) + 1e-5) * (1 + w.float())
    md = float((x.float() - ref).abs().max())
    ok = md <= 3e-2 and bool(x.isfinite().all())
    return ("PASS" if ok else "FAIL"), f"max_diff={md:.3g}"


def case_cascade_merge_state():
    """merge_state(v_a, s_a, v_b, s_b): weighted merge, log2-base LSE."""
    import flashinfer

    torch.manual_seed(3)
    B, Hh, Dd = 4, 8, 64
    v_a = (torch.randn(B, Hh, Dd) * 0.5).to(torch.float16).to(DEV).contiguous()
    v_b = (torch.randn(B, Hh, Dd) * 0.5).to(torch.float16).to(DEV).contiguous()
    s_a = torch.randn(B, Hh, device=DEV) * 0.5 + 3.0
    s_b = torch.randn(B, Hh, device=DEV) * 0.5 + 3.0
    v_out, s_out = flashinfer.merge_state(v_a, s_a, v_b, s_b)
    torch.cuda.synchronize()
    # log2-base reference (port convention confirmed by merge_states probe)
    wa, wb = torch.pow(2.0, s_a), torch.pow(2.0, s_b)
    ref_v = (wa.unsqueeze(-1) * v_a.float() + wb.unsqueeze(-1) * v_b.float()) / (wa + wb).unsqueeze(-1)
    m = torch.maximum(s_a, s_b)
    ref_s = m + torch.log2(torch.pow(2.0, s_a - m) + torch.pow(2.0, s_b - m))
    md_v = float((v_out.float() - ref_v).abs().max())
    md_s = float((s_out.float() - ref_s).abs().max())
    ok = md_v <= 2e-2 and md_s <= 2e-2
    return ("PASS" if ok else "FAIL"), f"v max_diff={md_v:.3g} lse max_diff={md_s:.3g}"


def case_page_append():
    """append_paged_kv_cache + get_batch_indices_positions + get_seq_lens."""
    import flashinfer

    torch.manual_seed(4)
    Hh, Dd, PS = 8, 128, 16
    seq_len = 8  # one request, one page
    paged_k = torch.zeros(1, PS, Hh, Dd, dtype=torch.float16, device=DEV)
    paged_v = torch.zeros(1, PS, Hh, Dd, dtype=torch.float16, device=DEV)
    append_k = (torch.randn(seq_len, Hh, Dd) * 0.5).to(torch.float16).to(DEV).contiguous()
    append_v = (torch.randn(seq_len, Hh, Dd) * 0.5).to(torch.float16).to(DEV).contiguous()
    kv_indices = torch.tensor([0], dtype=torch.int32, device=DEV)
    kv_indptr = torch.tensor([0, 1], dtype=torch.int32, device=DEV)
    kv_last_page_len = torch.tensor([seq_len], dtype=torch.int32, device=DEV)
    # helper: batch_indices / positions from append_indptr + seq_lens
    append_indptr = torch.tensor([0, seq_len], dtype=torch.int32, device=DEV)
    seq_lens_t = torch.tensor([seq_len], dtype=torch.int32, device=DEV)
    batch_indices, positions = flashinfer.get_batch_indices_positions(
        append_indptr, seq_lens_t, seq_len
    )
    torch.cuda.synchronize()
    ok_bi = bool(torch.equal(batch_indices.cpu(), torch.zeros(seq_len, dtype=torch.int32)))
    ok_pos = bool(torch.equal(positions.cpu(), torch.arange(seq_len, dtype=torch.int32)))
    flashinfer.append_paged_kv_cache(
        append_k, append_v, batch_indices, positions,
        (paged_k, paged_v), kv_indices, kv_indptr, kv_last_page_len, "NHD",
    )
    torch.cuda.synchronize()
    md_k = float((paged_k[0, :seq_len] - append_k).abs().max())
    md_v = float((paged_v[0, :seq_len] - append_v).abs().max())
    # get_seq_lens round-trip
    sl = flashinfer.get_seq_lens(kv_indptr, kv_last_page_len, PS)
    torch.cuda.synchronize()
    ok_sl = bool(torch.equal(sl.cpu(), seq_lens_t.cpu()))
    ok = ok_bi and ok_pos and md_k == 0.0 and md_v == 0.0 and ok_sl
    return ("PASS" if ok else "FAIL"), f"bi={ok_bi} pos={ok_pos} k={md_k:.3g} v={md_v:.3g} seqlens={ok_sl}"


def case_sampling_chain_spec():
    """chain_speculative_sampling: shape + token-range contract."""
    import flashinfer

    torch.manual_seed(5)
    # contract: draft_probs (B, NS, V); draft_token_ids (B, NS);
    # uniform_samples (B, NS+1); target_probs (B, NS+1, V); out (B, NS+1)
    B, V, NS = 4, 64, 3  # batch, vocab, num_spec_tokens
    draft_probs = torch.softmax(torch.randn(B, NS, V, device=DEV), -1)
    draft_tokens = torch.randint(0, V, (B, NS), device=DEV, dtype=torch.int32)
    uniform = torch.rand(B, NS + 1, device=DEV)
    target_probs = torch.softmax(torch.randn(B, NS + 1, V, device=DEV), -1)
    # returns (output_token_ids, accepted_token_num, emitted_token_num)
    out, acc, emit = flashinfer.chain_speculative_sampling(
        draft_probs, draft_tokens, uniform, target_probs
    )
    torch.cuda.synchronize()
    # output_token_ids: (B, NS + 1); rejected padded with -1
    ok_shape = out.shape == (B, NS + 1)
    ok_range = bool(((out >= -1) & (out < V)).all())
    ok_counts = bool((acc >= 0).all() and (emit >= 0).all())
    return ("PASS" if (ok_shape and ok_range and ok_counts) else "FAIL"), \
        f"shape={tuple(out.shape)} range_ok={ok_range} counts_ok={ok_counts}"


CASES = {
    "api_rope_varlen": case_rope_varlen,
    "api_rope_llama31": case_rope_llama31,
    "api_norm_gemma_fused_add": case_norm_gemma_fused_add,
    "api_cascade_merge_state": case_cascade_merge_state,
    "api_page_append": case_page_append,
    "api_sampling_chain_spec": case_sampling_chain_spec,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    args = ap.parse_args()
    cid = args.case
    if cid not in CASES:
        print(f"RESULT {cid} ERROR unknown-case")
        sys.exit(2)
    try:
        status, note = CASES[cid]()
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace(chr(10), " ")[:200]
        print(f"RESULT {cid} ERROR {msg}")
        sys.exit(1)
    print(f"RESULT {cid} {status} {note}")
    sys.exit(0 if status in ("PASS", "SKIP") else 1)


if __name__ == "__main__":
    main()
