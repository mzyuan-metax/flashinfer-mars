"""mini attention demo — flashinfer-mars 一键可跑案例。

演示 LLM 推理的两段式 attention 内核面（fa2 后端）：
  1. prefill（ragged KV，causal）：prompt 一次性算注意力；
  2. decode（paged KV）：把同一段 KV 装入页式缓存，续算 1 个 token。
每段都与 fp32 torch SDPA 参考对拍（数值契约），打印 max_diff 与结论。

运行（真机，GPU1）：
    CUDA_VISIBLE_DEVICES=1 python run_demo.py
依赖：flashinfer（本仓 wheel）+ torch（mars 构建）。确定性：固定种子。
预期输出见 results/demo_output.txt（一次真机运行的真实记录）。
"""

import math
import os
import sys

import torch
import torch.nn.functional as F

import flashinfer

DEV = "cuda"
H, D, PS = 8, 128, 16  # heads, head_dim, page_size
S_PROMPT = 32          # prompt tokens
SEED = 42


def sdpa_ref(q, k, v, causal, sm):
    """q/k/v: [S, H, D] fp32 参考。"""
    qt, kt, vt = q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
    return F.scaled_dot_product_attention(qt, kt, vt, is_causal=causal, scale=sm)[0].transpose(0, 1)


def main():
    torch.manual_seed(SEED)
    sm = 1.0 / math.sqrt(D)
    print(f"flashinfer {flashinfer.__version__} | torch {torch.__version__}")
    print(f"config: H={H} head_dim={D} page_size={PS} prompt={S_PROMPT} dtype=fp16 seed={SEED}")

    # ---- 共享 KV（prompt 段）----
    g = torch.Generator(device="cpu").manual_seed(SEED)
    q = (torch.randn(S_PROMPT, H, D, generator=g) * 0.5).to(torch.float16).to(DEV).contiguous()
    k = (torch.randn(S_PROMPT, H, D, generator=g) * 0.5).to(torch.float16).to(DEV).contiguous()
    v = (torch.randn(S_PROMPT, H, D, generator=g) * 0.5).to(torch.float16).to(DEV).contiguous()

    # ---- step 1: prefill（ragged，causal）----
    ws = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w_pre = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(ws, "NHD")
    qo_indptr = torch.tensor([0, S_PROMPT], dtype=torch.int32, device=DEV)
    w_pre.plan(qo_indptr, qo_indptr, H, H, D, D, causal=True, sm_scale=sm,
               q_data_type=torch.float16, kv_data_type=torch.float16)
    o_pre, lse = w_pre.run(q, k, v, return_lse=True)
    torch.cuda.synchronize()
    ref_pre = sdpa_ref(q.float(), k.float(), v.float(), True, sm)
    md_pre = float((o_pre.float() - ref_pre).abs().max())
    print(f"[prefill] ragged causal B=1 S={S_PROMPT}: max_diff vs SDPA = {md_pre:.3e} "
          f"finite={bool(o_pre.isfinite().all())}")

    # ---- step 2: decode（paged KV，续算 1 token）----
    n_pages = (S_PROMPT + PS - 1) // PS
    # 页式缓存：page i 存 token [i*PS, (i+1)*PS)
    k_cache = k.view(n_pages, PS, H, D).contiguous()
    v_cache = v.view(n_pages, PS, H, D).contiguous()
    q_next = (torch.randn(1, H, D, generator=g) * 0.5).to(torch.float16).to(DEV).contiguous()
    ws2 = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=DEV)
    w_dec = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws2, "NHD")
    # 页单位 indptr/indices/lastlen（上游契约：indptr 以页为单位索引 indices）
    indptr = torch.tensor([0, n_pages], dtype=torch.int32, device=DEV)
    indices = torch.arange(n_pages, dtype=torch.int32, device=DEV)
    lastlen = torch.tensor([S_PROMPT % PS or PS], dtype=torch.int32, device=DEV)
    w_dec.plan(indptr, indices, lastlen, H, H, D, PS,
               q_data_type=torch.float16, kv_data_type=torch.float16, sm_scale=sm)
    o_dec = w_dec.run(q_next, (k_cache, v_cache))
    torch.cuda.synchronize()
    # 参考：next token 对全部 S_PROMPT 个 token 做注意力
    ref_dec = F.scaled_dot_product_attention(
        q_next.float().transpose(0, 1).unsqueeze(0),
        k.float().transpose(0, 1).unsqueeze(0),
        v.float().transpose(0, 1).unsqueeze(0),
        scale=sm)[0].transpose(0, 1)
    md_dec = float((o_dec.float()[0] - ref_dec).abs().max())
    print(f"[decode ] paged B=1 kv={S_PROMPT} (1 token): max_diff vs SDPA = {md_dec:.3e} "
          f"finite={bool(o_dec.isfinite().all())}")

    ok = md_pre <= 2e-2 and md_dec <= 2e-2 and bool(o_pre.isfinite().all()) and bool(o_dec.isfinite().all())
    print(f"sample o_pre[0,0,:4]  = {o_pre[0, 0, :4].float().cpu().tolist()}")
    print(f"sample o_dec[0,0,:4]  = {o_dec[0, 0, :4].float().cpu().tolist()}")
    print("DEMO OK" if ok else "DEMO FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
