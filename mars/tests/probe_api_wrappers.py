"""Probe uncertain API surfaces (run once on real machine; results feed
mars/reports/api-coverage.md four-state classification).

Probes (contract-level; signatures verified against the port tree 2026-12-25):
  BatchDecodeMlaWithPagedKVCacheWrapper — MLA decode-side wrapper:
      plan(indptr, indices, last_page_len, num_qo_heads, head_dim_compressed_kv,
           page_size, sm_scale, ...) + run(q_nope, q_pe, ckv, kpe)
  BlockSparseAttentionWrapper — sparse orchestration layer:
      plan(indptr, indices, M, N, R, C, num_qo_heads, num_kv_heads, head_dim, ...)
      (plan-stage contract; run-stage block-sparse data layout pending deep-dive)
  SegmentGEMMWrapper — grouped/segment GEMM:
      determine_gemm_backend(device) + SegmentGEMMWrapper(ws).run(x, weights,
      batch_size, weight_column_major, seg_lens=...)

Usage: python probe_api_wrappers.py   (prints PROBE <name> <OK|FAIL> <detail>)
"""

import sys

import torch

import flashinfer

DEV = "cuda"


def probe_mla_decode_wrapper():
    """BatchDecodeMlaWithPagedKVCacheWrapper: plan + run small MLA decode."""
    H, CKV, KPE, PS = 4, 512, 64, 16
    seq_lens = [8, 16]
    g = torch.Generator(device="cpu").manual_seed(0)
    total_q = sum(seq_lens)
    q_nope = (torch.randn(total_q, H, CKV, generator=g) * 0.3).to(torch.float16).to(DEV).contiguous()
    q_pe = (torch.randn(total_q, H, KPE, generator=g) * 0.3).to(torch.float16).to(DEV).contiguous()
    pages_per = [(s + PS - 1) // PS for s in seq_lens]
    n_pages = sum(pages_per)
    ckv = (torch.randn(n_pages, PS, 1, CKV, generator=g) * 0.3).to(torch.float16).to(DEV).contiguous()
    kpe = (torch.randn(n_pages, PS, 1, KPE, generator=g) * 0.3).to(torch.float16).to(DEV).contiguous()
    ws = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = flashinfer.BatchDecodeMlaWithPagedKVCacheWrapper(ws)
    # page-unit indptr/indices/last_page_len (upstream contract)
    indptr, indices, lastlen = [0], [], []
    pg = 0
    for s in seq_lens:
        npages = (s + PS - 1) // PS
        for p in range(npages):
            indices.append(pg + p)
        pg += npages
        indptr.append(indptr[-1] + npages)
        lastlen.append((s - 1) % PS + 1)
    t = lambda x, dt: torch.tensor(x, dtype=dt, device=DEV)  # noqa: E731
    D = CKV + KPE
    w.plan(t(indptr, torch.int32), t(indices, torch.int32), t(lastlen, torch.int32),
           H, CKV, PS, 1.0 / (D ** 0.5), data_type=torch.float16)
    o = w.run(q_nope, q_pe, ckv, kpe)
    torch.cuda.synchronize()
    ok = bool(o.isfinite().all())
    return ok, f"out shape={tuple(o.shape)} finite={ok}"


def probe_block_sparse():
    """BlockSparseAttentionWrapper: plan-stage contract probe.

    M=8 qo rows, N=16 kv cols, block R=8 x C=16 -> MB=1 row-block, NB=1 col-block;
    one full block (nnz=1). Run-stage block-sparse data layout pending deep-dive.
    """
    from flashinfer.sparse import BlockSparseAttentionWrapper
    ws = torch.zeros(16 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w = BlockSparseAttentionWrapper(ws)
    indptr = torch.tensor([0, 1], dtype=torch.int32, device=DEV)   # MB+1 entries
    indices = torch.tensor([0], dtype=torch.int32, device=DEV)      # nnz=1, < NB=1
    w.plan(indptr, indices, 8, 16, 8, 16, 4, 4, 128,
           causal=False, q_data_type=torch.float16, kv_data_type=torch.float16)
    torch.cuda.synchronize()
    return True, "plan accepted (MB=1 NB=1 nnz=1; run-stage layout pending deep-dive)"


def probe_segment_gemm():
    """SegmentGEMMWrapper: backend resolution + minimal run."""
    from flashinfer.gemm import SegmentGEMMWrapper, determine_gemm_backend
    dev = torch.device("cuda")
    try:
        be = determine_gemm_backend(dev)
    except Exception as e:  # noqa: BLE001
        return False, f"determine_gemm_backend raised: {str(e)[:120]}"
    ws = torch.zeros(16 * 1024 * 1024, dtype=torch.int8, device=DEV)
    try:
        w = SegmentGEMMWrapper(ws)  # backend="auto" -> determine_gemm_backend at run
        x = (torch.randn(64, 32, generator=torch.Generator(device="cpu").manual_seed(0)) * 0.3)
        x = x.to(torch.float16).to(DEV).contiguous()
        weights = (torch.randn(4, 32, 16, generator=torch.Generator(device="cpu").manual_seed(1)) * 0.3)
        weights = weights.to(torch.float16).to(DEV).contiguous()
        seg_lens = torch.tensor([16, 16, 16, 16], dtype=torch.int32, device=DEV)
        y = w.run(x, weights, 4, False, seg_lens=seg_lens)
        torch.cuda.synchronize()
        ok = bool(y.isfinite().all()) and y.shape[0] == 64
        return ok, f"backend={be} run shape={tuple(y.shape)} finite={ok}"
    except Exception as e:  # noqa: BLE001
        return False, f"backend={be} run raised: {str(e)[:140]}"


PROBES = {
    "BatchDecodeMlaWithPagedKVCacheWrapper": probe_mla_decode_wrapper,
    "BlockSparseAttentionWrapper": probe_block_sparse,
    "SegmentGEMMWrapper": probe_segment_gemm,
}


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for name, fn in PROBES.items():
        if only and only != name:
            continue
        try:
            ok, detail = fn()
        except Exception as e:  # noqa: BLE001
            ok, detail = False, f"{type(e).__name__}: {str(e)[:160]}"
        print(f"PROBE {name} {'OK' if ok else 'FAIL'} {detail}", flush=True)


if __name__ == "__main__":
    main()
