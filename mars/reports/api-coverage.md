# 函数 API 覆盖清单（摘要）— flashinfer-mars

> 五类覆盖之**函数 API** 类（本项目涉及）。口径：`flashinfer/__init__.py` 顶层公开
> 导出 50 项（ast 静态枚举）。逐项明细（四态 + 原因）见
> [../docs/api-surface.md](../docs/api-surface.md)；测试代码 [../tests/](../tests/)。

## 覆盖率结论（2026-12-25 真机复跑）

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 44 | 88.0% |
| 不支持 ❌ | 2 | 4.0% |
| 初判不支持 ⏳ | 4 | 8.0% |
| **合计** | **50** | 100% |

**函数 API 覆盖率 = 44/(44+2) = 95.7%**（不含初判不支持 4 项）。

## 支持（✅，44 项摘要）

attention wrappers（4/5）、activation（3）、norm（4）、rope 全族（10）、sampling
全族（11）、quantization/page/cascade（8/9）、GDN decode 族（3/4）、jit 模块（JIT
编译链实证）。数值/契约验证见 docs/api-surface.md 逐项表。

## 不支持（❌，2 项，原因具体）

| 项 | 原因 |
|---|---|
| chunk_gated_delta_rule | fi 原生后端 kernel 缺陷（非有限输出，厂商一致）+ fla 后端需另装包 |
| cutlass_fused_moe | sm80 路径 kernel 缺陷（厂商一致）+ fp8 输入策略门控 |

## 初判不支持（⏳，4 项，待深挖，不计分母）

BatchDecodeMlaWithPagedKVCacheWrapper、BlockSparseAttentionWrapper、
SegmentGEMMWrapper（探针定界中）、merge_states（开放项 KI-FI-07）。

## 转支持（⬆️）

本轮无。
