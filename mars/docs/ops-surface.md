# 算子/内核族逐项清单（四态）— flashinfer-mars

> 覆盖类别：**算子**（attention 内核族 + 功能算子）。四态：支持 ✅ / 不支持 ❌ /
> 初判不支持 ⏳（待深挖）/ 转支持 ⬆️（本轮无）。覆盖率 =（支持+转支持）/（支持+转支持+不支持），
> 初判不支持不计入分母。验证方式列引用 `mars/tests/` 套件与真机结果（AGENTS.md §6）。
> 设备泛称 Mars GPU；容差为 fp16 2e-2 / bf16 3e-2 数值契约。

## A. attention 内核族（fa2 后端主路径）

| # | 内核族 | 状态 | 验证方式 / 结果 |
|---|---|---|---|
| A1 | decode paged f16/bf16，hd 64/128/256，满页/部分页，B=1/4/8 | 支持 ✅ | `test_attention_ref.py` 7 case，max_diff ≤1.8e-3；轨 2 厂商 bit-exact |
| A2 | prefill ragged f16/bf16，hd 64/128/192+128/256，causal/非 causal/不等长 | 支持 ✅ | 7 case，max_diff ≤4.7e-4；轨 2 厂商 bit-exact |
| A3 | prefill paged f16/bf16 hd128（context 阶段） | 支持 ✅ | 2 case，max_diff ≤7.1e-4；轨 2 厂商 bit-exact |
| A4 | MLA paged（q_nope/q_pe + ckv/kpe cache）f16/bf16 | 支持 ✅ | 2 case，max_diff ≤2.7e-4 / 2.2e-3；轨 2 厂商 bit-exact |
| A5 | fp8_e4m3 KV decode（软件路径：dequant→FP16 语义） | 支持 ✅ | `fp8_dec_e4m3_hd128`（JIT 模块）8.7e-4 vs 反量化参考；**非原生 FP8**（硬件无 FP8） |
| A6 | fp8_e4m3 KV prefill（ragged/paged） | 不支持 ❌ | 硬件门控：原生 FP8 prefill 为 htcore1600 世代能力；运行时 Memory Violation trap（ragged/paged、causal/非 causal 均现），厂商参照同 trap（两侧一致）。KNOWN-ISSUES KI-FI-04 |
| A7 | GDN decode（原生 AOT kernel，state 原地更新） | 支持 ✅ | `gdn_decode_f16_sanity`：有限值 + state 更新；轨 2 厂商一致 |
| A8 | GDN chunk（fi 原生后端，head_size=128） | 不支持 ❌ | 输出非有限值；厂商参照同输入同输出（两侧 identical → 非移植分歧，kernel 缺陷/门控）。KNOWN-ISSUES KI-FI-08 |
| A9 | GDN chunk（fla 后端，capability<8.6 默认路由） | 初判不支持 ⏳ | 需另装 flash-linear-attention 包；本测试环境未装 → runner SKIP（条件注释）。待深挖：fla 包在位后的对拍 |

**attention 内核族小计**：支持 = A1,A2,A3,A4,A5,A7 = **6**；不支持 = A6,A8 = **2**；
初判不支持 = A9 = **1**（不计分母）。覆盖率 = 6/(6+2) = **75.0%**（不含初判）。

## B. 功能算子

| # | 算子 | 状态 | 验证方式 / 结果 |
|---|---|---|---|
| B1 | activation：silu_and_mul / gelu_and_mul / gelu_tanh_and_mul | 支持 ✅ | 3 case，max_diff ≤2.4e-4；轨 2 厂商 bit-exact |
| B2 | norm：rmsnorm / fused_add_rmsnorm / gemma_rmsnorm（bf16） | 支持 ✅ | 3 case，max_diff ≤1.6e-2；轨 2 厂商 bit-exact |
| B3 | norm：gemma_fused_add_rmsnorm | 支持 ✅ | `test_api_surface.py`（x+=r 后 gemma-rmsnorm 参考对拍） |
| B4 | rope：apply_rope_with_cos_sin_cache（neo/x） | 支持 ✅ | max_diff 9.7e-4；轨 2 厂商 bit-exact |
| B5 | rope 变体族：apply_rope(_inplace/_pos_ids/_pos_ids_inplace)、apply_llama31_rope ×4 | 支持 ✅（族级） | `test_api_surface.py`：out-of-place==in-place 逐位一致 + 有限性 + llama31 调度区别于 plain rope；同 AOT rope 模块（B4 数值已实证） |
| B6 | sampling renorm：top_k_renorm_probs / top_p_renorm_probs | 支持 ✅ | 确定性对拍 ≤1e-4 |
| B7 | sampling 扩展族：softmax / sampling_from_probs / top_k / top_p / min_p / top_k_top_p（logits/probs）/ top_k_mask_logits | 支持 ✅ | `test_sampling_ext.py` 8 case：支持集契约（top-k/top-p/min-p 成员资格）+ 确定性复现 + mask -inf 语义 |
| B8 | chain_speculative_sampling | 支持 ✅ | `test_api_surface.py`：shape (B, NS+1) + token 范围 [-1, V) 契约 |
| B9 | packbits / segment_packbits（int4 位打包面） | 支持 ✅ | roundtrip 0 误差；gate 探针 OK；软件位操作，硬件无关 |
| B10 | cascade：merge_state / merge_state_in_place | 支持 ✅ | `test_api_surface.py`：log2 基加权合并参考对拍 |
| B11 | merge_states（多 state 合并） | 初判不支持 ⏳ | 开放项：log2 基 LSE 语义经确定性探针确认（权重=2^s 精确吻合），随机输入偏差 max 0.205/mean 0.018 待定性。KNOWN-ISSUES KI-FI-07。runner 登记预期 FAIL（文档化开放项） |
| B12 | page 工具：append_paged_kv_cache / get_batch_indices_positions / get_seq_lens | 支持 ✅ | `test_api_surface.py`：append 回读 0 误差 + 工具函数 round-trip |
| B13 | append_paged_mla_kv_cache | 支持 ✅（族级） | MLA 页式 cache 契约经 BatchMLAPagedAttentionWrapper 实证（A4）；本函数为同契约薄封装 |
| B14 | cutlass_fused_moe（fp16 权重） | 不支持 ❌ | sm80 路径 kernel 缺陷：输出与参考偏差 ~5.3e4（有限但错误）；厂商参照同缺陷。KNOWN-ISSUES KI-FI-05 |
| B15 | cutlass_fused_moe（fp8_e4m3 权重） | 不支持 ❌ | 同上（max_diff 0.305） |
| B16 | cutlass_fused_moe（fp8 输入） | 不支持 ❌ | 显式拒绝 NotImplementedError（策略门控，非缺陷；SM80 无 fp8 输入路径） |
| B17 | BatchDecodeMlaWithPagedKVCacheWrapper（MLA decode 侧 wrapper） | 初判不支持 ⏳ | 本轮探针定界中（probe_api_wrappers.py）；MLA kernel 面经 A4 实证，decode 侧 wrapper 契约待验证 |
| B18 | BlockSparseAttentionWrapper（块稀疏编排层） | 初判不支持 ⏳ | 探针定界中；底层 batch_decode/prefill + segment_packbits 内核面已实证（A1/A2/B9），编排层契约待验证 |
| B19 | SegmentGEMMWrapper（分组 GEMM） | 初判不支持 ⏳ | 探针定界中；sm90/sm100 路径不在构建面（PORT-DIFF §5），非 sm90 路径待验证 |

**功能算子小计**：支持 = B1-B10,B12,B13 = **12**；不支持 = B14,B15,B16 = **3**；
初判不支持 = B11,B17,B18,B19 = **4**（不计分母）。
覆盖率 = 12/(12+3) = **80.0%**（不含初判）。

## C. 编译链/加载面（非五类覆盖类别，附记）

| 项 | 状态 | 说明 |
|---|---|---|
| AOT fatbin 多架构（htcore1000/1500/1600） | 支持 ✅ | 79/79 模块；`test_aot_fatbin.py`：清单 + 8 样本三架构标记 + 加载运行 |
| tvm-ffi FFI 链（load_module/DLPack/hpcc 设备类型） | 支持 ✅ | `test_tvm_ffi.py` 5 case（含 torch→DLPack→htcc kernel→torch roundtrip） |
| JIT 运行时编译链 | 支持 ✅ | fp8_e4m3 decode JIT 编译→加载→运行（8.7e-4）；`aot_jit_fallback` 条件用例（FI_TEST_JIT=1） |
| AOT/JIT 产物加载符号缺口 | 支持 ✅（修复后） | KI-FI-01：RTLD_GLOBAL 预加载 libruntime_cu + libhpcc_mathlib_host（2026-12-25 修复，全套件复跑确认） |

## 汇总

| 类别 | 支持 | 不支持 | 初判不支持 | 覆盖率（不含初判） |
|---|---|---|---|---|
| attention 内核族 | 6 | 2 | 1 | 75.0% |
| 功能算子 | 12 | 3 | 4 | 80.0% |
| **算子合计** | **18** | **5** | **5** | **78.3%** |

> 不支持项原因均具体（硬件门控 / kernel 缺陷厂商一致 / 策略门控）；初判不支持项
> 待深挖方向见 KNOWN-ISSUES 与探针脚本。B17-B19 探针定界后更新本表。
