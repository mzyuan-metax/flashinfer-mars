"""Shared test library for flashinfer-mars dual-track verification.

Track 1 (torch reference): kernel output vs fp32 torch reference (SDPA /
manual formulas). Track 2 (vendor oracle): kernel output vs the reference
vendor wheel output on identical inputs (dump/compare).

Each case runs in its own subprocess (see run_suite.py) so that a device
trap in one case cannot contaminate the others.

Usage (single case, used by the driver):
    python test_attention_ref.py --case <case_id> [--dump <dir>]
    python test_quant_gating.py  --case <case_id>
    python run_suite.py --install <dir> [--dump <dir>] [--report <json>]
    python run_suite.py --compare <dirA> <dirB>
"""

import math
import os
import subprocess
import sys

import torch
import torch.nn.functional as F

DEV = "cuda"
TOL = {torch.float16: 2e-2, torch.bfloat16: 3e-2, torch.float32: 1e-4}


def sdpa_ref(q, k, v, causal, sm_scale=None):
    """q/k/v: [B, S, H, D] -> attention -> [B, S, H, D] (fp32)."""
    qr, kr, vr = q.float().transpose(1, 2), k.float().transpose(1, 2), v.float().transpose(1, 2)
    return F.scaled_dot_product_attention(qr, kr, vr, is_causal=causal, scale=sm_scale).transpose(1, 2)


def per_seq_refs(q, k, v, seq_lens, sm_scale):
    """Per-request reference for variable-length batches.

    q/k/v: [total, H, D]; seq_lens: list of per-request lengths.
    Returns list of [S_b, H, D] fp32 tensors.
    """
    outs = []
    off = 0
    for s in seq_lens:
        sl = slice(off, off + s)
        r = F.scaled_dot_product_attention(
            q[sl].float().transpose(0, 1).unsqueeze(0),
            k[sl].float().transpose(0, 1).unsqueeze(0),
            v[sl].float().transpose(0, 1).unsqueeze(0),
            is_causal=True,
            scale=sm_scale,
        )[0].transpose(0, 1)
        outs.append(r)
        off += s
    return outs


def make_paged_kv(pages, PS, H, D, dtype, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = (torch.randn(pages, PS, H, D, generator=g) * 0.5).to(dtype).to(DEV)
    v = (torch.randn(pages, PS, H, D, generator=g) * 0.5).to(dtype).to(DEV)
    # NOTE: mars torch H2D of leading-1 4D tensors yields a physically
    # transposed (non-contiguous) layout; force contiguity for the kernels.
    return k.contiguous(), v.contiguous()


def page_indices_for(seq_lens, PS, base=0):
    """Build (indptr_page_units, indices, lastlen) for page-unit semantics:
    indptr indexes the indices array in PAGE units (one index entry per page),
    matching the upstream flashinfer contract.
    """
    indptr = [0]
    indices = []
    lastlen = []
    pg = base
    for s in seq_lens:
        npages = (s + PS - 1) // PS
        for p in range(npages):
            indices.append(pg + p)
        pg += npages
        indptr.append(indptr[-1] + npages)
        lastlen.append((s - 1) % PS + 1)
    return (
        torch.tensor(indptr, dtype=torch.int32, device=DEV),
        torch.tensor(indices, dtype=torch.int32, device=DEV),
        torch.tensor(lastlen, dtype=torch.int32, device=DEV),
    )


def decode_case(flashinfer, *, dtype, head_dim_qk, head_dim_vo, seq_lens, fp8_kv=False, seed=0):
    """Run BatchDecodeWithPagedKVCacheWrapper; returns (out, meta)."""
    torch.manual_seed(seed)
    H, D, PS = 8, head_dim_qk, 16
    vo = head_dim_vo
    sm = 1.0 / math.sqrt(D)
    B = len(seq_lens)
    q = (torch.randn(B, H, D, generator=torch.Generator(device="cpu").manual_seed(seed)) * 0.5).to(dtype).to(DEV)
    q = q.contiguous()
    pages_per = [(s + PS - 1) // PS for s in seq_lens]
    n_pages = sum(pages_per)
    if fp8_kv:
        g = torch.Generator(device="cpu").manual_seed(seed + 1)
        k_cache = (torch.randn(n_pages, PS, H, D, generator=g) * 0.5).to(torch.float8_e4m3fn).to(DEV)
        v_cache = (torch.randn(n_pages, PS, H, D, generator=g) * 0.5).to(torch.float8_e4m3fn).to(DEV)
        k_cache = k_cache.contiguous(); v_cache = v_cache.contiguous()
        kv_dt = torch.float8_e4m3fn
    else:
        k_cache, v_cache = make_paged_kv(n_pages, PS, H, D, dtype, seed + 1)
        kv_dt = dtype
    ws = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
    indptr, indices, lastlen = page_indices_for(seq_lens, PS)
    w.plan(
        indptr, indices, lastlen, H, H, D, PS,
        q_data_type=dtype, kv_data_type=kv_dt, sm_scale=sm,
    )
    o = w.run(q, (k_cache, v_cache))
    torch.cuda.synchronize()
    # reference
    ref = torch.empty(B, H, vo, dtype=torch.float32, device=DEV)
    pg = 0
    for b, s in enumerate(seq_lens):
        npages = pages_per[b]
        page_ids = list(range(pg, pg + npages))
        pg += npages
        toks = torch.tensor(
            [page_ids[t // PS] for t in range(s)], dtype=torch.long, device=DEV
        )
        offs = torch.arange(s, device=DEV) % PS
        ks = k_cache[toks, offs].float()
        vs = v_cache[toks, offs].float()
        if vo != D:  # MLA-style decode (qk dim != vo dim) handled by caller
            raise NotImplementedError("vo != head_dim not supported in decode_case")
        for h in range(H):
            ref[b, h] = F.scaled_dot_product_attention(
                q[b, h].float().unsqueeze(0).unsqueeze(0),
                ks[:, h, :].unsqueeze(0),
                vs[:, h, :].unsqueeze(0),
                scale=sm,
            )[0, 0]
    md = float((o.float() - ref).abs().max())
    return o, {"max_diff": md, "tol": TOL.get(dtype, 2e-2), "finite": bool(o.isfinite().all())}


def prefill_ragged_case(flashinfer, *, dtype, head_dim_qk, head_dim_vo, seq_lens, causal=True, seed=0):
    torch.manual_seed(seed)
    H, D, PS = 8, head_dim_qk, 16
    sm = 1.0 / math.sqrt(D)
    total = sum(seq_lens)
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(total, H, D, generator=g) * 0.5).to(dtype).to(DEV)
    # k has head_dim_qk dims; v has head_dim_vo dims (may differ, e.g. 192/128)
    k = (torch.randn(total, H, head_dim_qk, generator=g) * 0.5).to(dtype).to(DEV)
    v = (torch.randn(total, H, head_dim_vo, generator=g) * 0.5).to(dtype).to(DEV)
    q = q.contiguous(); k = k.contiguous(); v = v.contiguous()
    ws = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD")
    qo_indptr = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seq_lens), 0)), dtype=torch.int32, device=DEV
    )
    w.plan(
        qo_indptr, qo_indptr, H, H, D, head_dim_vo,
        causal=causal, sm_scale=sm, q_data_type=dtype, kv_data_type=dtype,
    )
    o, lse = w.run(q, k, v, return_lse=True)
    torch.cuda.synchronize()
    refs = per_seq_refs(q, k, v, seq_lens, sm) if causal else None
    if not causal:
        # non-causal: full attention within each request
        refs = []
        off = 0
        for s in seq_lens:
            sl = slice(off, off + s)
            refs.append(F.scaled_dot_product_attention(
                q[sl].float().transpose(0, 1).unsqueeze(0),
                k[sl].float().transpose(0, 1).unsqueeze(0),
                v[sl].float().transpose(0, 1).unsqueeze(0),
                scale=sm,
            )[0].transpose(0, 1))
            off += s
    ref = torch.cat([r for r in refs], 0)
    md = float((o.float() - ref).abs().max())
    return o, {"max_diff": md, "tol": TOL.get(dtype, 2e-2), "finite": bool(o.isfinite().all())}


def prefill_paged_case(flashinfer, *, dtype, head_dim, seq_lens, seed=0):
    """Paged-KV prefill (context phase): q attends to a paged KV cache, non-causal."""
    torch.manual_seed(seed)
    H, D, PS = 8, head_dim, 16
    sm = 1.0 / math.sqrt(D)
    total_q = sum(seq_lens)
    g = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn(total_q, H, D, generator=g) * 0.5).to(dtype).to(DEV)
    q = q.contiguous()
    pages_per = [(s + PS - 1) // PS for s in seq_lens]
    n_pages = sum(pages_per)
    k_cache, v_cache = make_paged_kv(n_pages, PS, H, D, dtype, seed + 1)
    ws = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD")
    qo_indptr = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seq_lens), 0)), dtype=torch.int32, device=DEV
    )
    kv_indptr = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(pages_per), 0)), dtype=torch.int32, device=DEV
    )
    kv_indices = torch.arange(n_pages, dtype=torch.int32, device=DEV)
    lastlen = torch.tensor([(s - 1) % PS + 1 for s in seq_lens], dtype=torch.int32, device=DEV)
    w.plan(
        qo_indptr, kv_indptr, kv_indices, lastlen, H, H, D, PS,
        causal=False, sm_scale=sm, q_data_type=dtype, kv_data_type=dtype,
    )
    o, lse = w.run(q, (k_cache, v_cache), return_lse=True)
    torch.cuda.synchronize()
    # reference: each request's q attends to its pages' tokens (first s tokens)
    ref = torch.empty(total_q, H, D, dtype=torch.float32, device=DEV)
    off_q, off_p = 0, 0
    for b, s in enumerate(seq_lens):
        npages = pages_per[b]
        toks = torch.tensor(
            [off_p + t // PS for t in range(s)], dtype=torch.long, device=DEV
        )
        offs = torch.arange(s, device=DEV) % PS
        ks = k_cache[toks, offs].float()
        vs = v_cache[toks, offs].float()
        ref[off_q:off_q + s] = F.scaled_dot_product_attention(
            q[off_q:off_q + s].float().transpose(0, 1).unsqueeze(0),
            ks.transpose(0, 1).unsqueeze(0),
            vs.transpose(0, 1).unsqueeze(0),
            scale=sm,
        )[0].transpose(0, 1)
        off_q += s
        off_p += npages
    md = float((o.float() - ref).abs().max())
    return o, {"max_diff": md, "tol": TOL.get(dtype, 2e-2), "finite": bool(o.isfinite().all())}


def mla_case(flashinfer, *, dtype, seq_lens, seed=0):
    """BatchMLAPagedAttentionWrapper: absorbed MLA decode.

    run(q_nope, q_pe, ckv_cache, kpe_cache):
      q_nope: [total_q, H, ckv]; q_pe: [total_q, H, kpe]
      ckv_cache/kpe_cache: [num_pages, page_size, 1, ckv/kpe] (NHD, single KV head)
    Reference: score = q_nope·ckv + q_pe·kpe; out = softmax(score)·ckv (v = ckv).
    """
    torch.manual_seed(seed)
    H, CKV, KPE, PS = 8, 512, 64, 16
    g = torch.Generator(device="cpu").manual_seed(seed)
    total_q = sum(seq_lens)
    q_nope = (torch.randn(total_q, H, CKV, generator=g) * 0.3).to(dtype).to(DEV).contiguous()
    q_pe = (torch.randn(total_q, H, KPE, generator=g) * 0.3).to(dtype).to(DEV).contiguous()
    pages_per = [(s + PS - 1) // PS for s in seq_lens]
    n_pages = sum(pages_per)
    ckv_cache = (torch.randn(n_pages, PS, 1, CKV, generator=g) * 0.3).to(dtype).to(DEV).contiguous()
    kpe_cache = (torch.randn(n_pages, PS, 1, KPE, generator=g) * 0.3).to(dtype).to(DEV).contiguous()
    ws = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchMLAPagedAttentionWrapper(ws)
    qo_indptr = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(seq_lens), 0)), dtype=torch.int32, device=DEV
    )
    kv_indptr = torch.tensor(
        [0] + list(torch.cumsum(torch.tensor(pages_per), 0)), dtype=torch.int32, device=DEV
    )
    kv_indices = torch.arange(n_pages, dtype=torch.int32, device=DEV)
    kv_len = torch.tensor(seq_lens, dtype=torch.int32, device=DEV)
    D = CKV + KPE
    sm = 1.0 / math.sqrt(D)
    w.plan(
        qo_indptr, kv_indptr, kv_indices, kv_len, H, CKV, KPE, PS,
        causal=True, sm_scale=sm, q_data_type=dtype, kv_data_type=dtype,
    )
    o = w.run(q_nope, q_pe, ckv_cache, kpe_cache)
    torch.cuda.synchronize()
    # reference per request (causal, q_len == kv_len per request)
    ref = torch.empty_like(o, dtype=torch.float32)
    off_q, off_p = 0, 0
    for b, s in enumerate(seq_lens):
        toks = torch.tensor(
            [off_p + t // PS for t in range(s)], dtype=torch.long, device=DEV
        )
        offs = torch.arange(s, device=DEV) % PS
        kc = ckv_cache[toks, offs, 0].float()  # [s, CKV]
        kp = kpe_cache[toks, offs, 0].float()  # [s, KPE]
        qn = q_nope[off_q:off_q + s].float()  # [s, H, CKV]
        qp = q_pe[off_q:off_q + s].float()   # [s, H, KPE]
        scores = torch.einsum("qhc,kc->qhk", qn, kc) + torch.einsum("qhp,kp->qhk", qp, kp)
        scores = scores * sm
        mask = torch.triu(torch.ones(s, s, device=DEV, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask.unsqueeze(1), float("-inf"))  # [s,1,s] broadcast over heads
        w_ = torch.softmax(scores, dim=-1)
        ref[off_q:off_q + s] = torch.einsum("qhk,kc->qhc", w_, kc)
        off_q += s
        off_p += pages_per[b]
    md = float((o.float() - ref).abs().max())
    return o, {"max_diff": md, "tol": TOL.get(dtype, 5e-2), "finite": bool(o.isfinite().all())}


def dump_tensor(dump_dir, case_id, name, t):
    os.makedirs(dump_dir, exist_ok=True)
    torch.save(t.detach().cpu(), os.path.join(dump_dir, f"{case_id}__{name}.pt"))
