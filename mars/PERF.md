# PERF — 性能基准与优化台账（flashinfer-mars）

> `mars-hpcc-github` §6A.15：**SDK 同口径第一基线** + 真实绝对值；**基线不是上限**
> （达到基线不代表优化结束，须评估优化空间）。原始数据入 `benchmarks/data/`。
> 设备泛称 Mars GPU；测量条件（卡号/负载态/迭代数）随数据记录。

## 基线口径

- **第一基线 = Mars SDK 生态算子库同 shape/dtype/精度实测**：本项目对照
  **FA2（flash-attention-mars 2.6.3，mars 构建）**——该库经 flash-attention-mars
  项目真卡验证与 SDK 原生 **HCFLASH**（libhcFlashAttn.so）同代（同进程受控均值比
  1.001×，d=128 峰值 140.3 vs 143.8 TFLOPS），故 FA2-mars 为 HCFLASH 的等价参照。
- **跨口径参考**（仅参照，非基线）：torch SDPA（fp32 参考路径）。
- 计时：CUDA events，中位数（warmup 后 N 迭代）；TFLOPS = 4·S_q·S_kv·H·D（causal ×0.5）。

## 基准脚本

`mars/benchmarks/bench_attention.py`（一键；`--quick` 缩减迭代）：
- decode paged：B×H×hd128，kv_len {512, 2048, 8192} + 混合 {512,2048,8192,16384}，fp16；
- prefill ragged causal：S {1024, 4096, 8192} + {1024,4096,8192}，fp16 + bf16，hd128；
- 对照：flashinfer（本仓 AOT）vs flash_attn（FA2-mars）；数值 spot-check vs SDPA。

## 实测结果（真机，GPU1，空闲态）

> 测量条件：Mars GPU（htcore1000 世代），SDK 3.10.2.6，torch 2.13.1+hpcc，
> flashinfer 0.2.6+hpcc（AOT），flash_attn 2.6.3；20 迭代取中位（warmup 5）；
> 原始数据 `benchmarks/data/bench_attention.json`。

<!-- BENCH_TABLE_START -->
| 用例 | flashinfer (ms / TFLOPS) | FA2-mars (ms / TFLOPS) | 加速比 (fi vs fa) | max_diff vs SDPA |
|---|---|---|---|---|
<!-- BENCH_TABLE_END -->

（待基准实跑后填充——见 benchmarks/data/ 原始 JSON。）

## 优化台账（平台特性性能优化）

> 逐项记录「优化项 | 依托平台特性 | 优化前 | 优化后 | 收益 | 回退条件 | 对应提交」。
> 基线不是上限：对照 flash-attention-mars 的 host dispatch 调优经验（config selector
> + per-shape 表 + grid layout，纯 host 改动免重编 kernel），评估本仓 attention 面
> 的同类优化空间。

| 优化项 | 依托特性 | 优化前 | 优化后 | 收益 | 回退条件 | 提交 |
|---|---|---|---|---|---|---|
| （本轮无——首版基线建立；优化空间评估见下） | — | — | — | — | — | — |

## 优化空间评估（基线不是上限）

- **host dispatch / tile config**：flash-attention-mars 实测 host 层 config selector +
  grid layout 可取 +9%～+38%（免重编 device kernel）。本仓 AOT 矩阵的 config 实例化
  与 host dispatch 是否非最优，待逐 shape 扫描评估（参照 FA2 的 24 形状网格 + 重复
  取中位方法）。
- **split-KV / 长序列 decode**：htcore1000 split-KV 前向 ATU trap（flash-attention
  技能定界）——本仓 decode 长序列路径若触发同类构造需绕行评估。
- **结论登记**：评估完成后在此登记「有空间→继续优化 / 确无空间→判断依据与回退条件」。

## 与 SDK 基线的关系声明

本仓为推理内核库（非 SDK 自带算子），第一基线取生态等价库（FA2-mars ≈ HCFLASH）
同口径实测；绝对值与测试条件如上。基线值非上限——优化空间评估见上节。
