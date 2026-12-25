# mini attention demo — 两段式 attention 内核面演示

LLM 推理的两段式 attention（fa2 后端）一键演示：

1. **prefill**（ragged KV，causal）：prompt 段一次性注意力；
2. **decode**（paged KV）：同段 KV 装入页式缓存，续算 1 个 token。

每段与 fp32 torch SDPA 参考对拍（数值契约容差 fp16 ≤ 2e-2），固定种子、确定性可复现。

## 运行

```bash
# 真机（GPU1；HPCC_PATH 环境见 mars/ENV.md）
CUDA_VISIBLE_DEVICES=1 python run_demo.py
```

依赖：flashinfer（本仓 wheel，AOT 内核在位）+ torch（mars 构建）。无需 JIT 编译
（全部走 AOT 模块），运行约 10 秒。

## 预期输出

```
flashinfer 0.2.6+... | torch 2.13.1+...
config: H=8 head_dim=128 page_size=16 prompt=32 dtype=fp16 seed=42
[prefill] ragged causal B=1 S=32: max_diff vs SDPA = <2e-3 量级> finite=True
[decode ] paged B=1 kv=32 (1 token): max_diff vs SDPA = <1e-3 量级> finite=True
sample o_pre[0,0,:4]  = [...]
sample o_dec[0,0,:4]  = [...]
DEMO OK
```

真机运行记录：[results/demo_output.txt](results/demo_output.txt)。
