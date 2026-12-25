# 算子覆盖清单（摘要）— flashinfer-mars

> 五类覆盖之**算子**类（本项目涉及；CLI/服务 API/Web 不涉及，整行不写）。
> 逐项明细（四态 + 原因）见 [../docs/ops-surface.md](../docs/ops-surface.md)；
> 测试代码 [../tests/](../tests/)；真机数据与复现入口见根目录 AGENTS.md §6。

## 覆盖率结论（2026-12-25 真机复跑）

| 类别 | 支持 | 不支持 | 初判不支持 | 覆盖率（不含初判） |
|---|---|---|---|---|
| attention 内核族（fa2 后端） | 6 | 2 | 1 | 75.0% |
| 功能算子 | 12 | 3 | 4 | 80.0% |
| **合计** | **18** | **5** | **5** | **78.3%** |

## 支持（✅，18 项摘要）

- **attention**：decode paged（f16/bf16 × hd64/128/256 × 满/部分页）、prefill ragged
  （hd64/128/192+128/256，causal/非/不等长）、prefill paged、MLA paged（f16/bf16）、
  fp8_e4m3 KV decode（软件 dequant 路径）、GDN decode（原生 AOT）。
  数值契约：max_diff ≤1.8e-3（fp16 2e-2 / bf16 3e-2 容差内）；轨 2 厂商 oracle
  可比用例 **bit-exact**。
- **功能算子**：activation ×3、norm ×4、rope 全族（10）、sampling 全族（11）、
  packbits/segment_packbits、cascade merge、page 工具（append/get_*）。

## 不支持（❌，5 项，原因具体）

| 项 | 原因 |
|---|---|
| fp8_e4m3 KV prefill | 硬件门控：原生 FP8 prefill 为 htcore1600 世代能力；运行时 trap，厂商参照一致 |
| GDN chunk（fi 原生后端） | kernel 输出非有限；厂商参照 identical（非移植分歧） |
| cutlass_fused_moe fp16 | sm80 路径 kernel 缺陷（偏差 ~5.3e4）；厂商参照同缺陷 |
| cutlass_fused_moe fp8 权重 | 同上 |
| cutlass_fused_moe fp8 输入 | 策略门显式拒绝（NotImplementedError，非缺陷） |

## 初判不支持（⏳，5 项，待深挖，不计分母）

GDN chunk fla 后端（需另装包）、merge_states（开放项 KI-FI-07）、
BatchDecodeMlaWithPagedKVCacheWrapper / BlockSparseAttentionWrapper /
SegmentGEMMWrapper（探针定界中，见 ops-surface.md）。

## 转支持（⬆️）

本轮无。
