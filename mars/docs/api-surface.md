# 函数 API 逐项清单（四态）— flashinfer-mars

> 覆盖类别：**函数 API**（flashinfer 公开 API 面）。口径：`flashinfer/__init__.py`
> 顶层公开导出 **50 项**（ast 静态枚举，2026-12-25 复核 HEAD）；模块内私有/下划线
> 函数不计。四态：支持 ✅ / 不支持 ❌ / 初判不支持 ⏳（待深挖）/ 转支持 ⬆️（本轮无）。
> 覆盖率 =（支持+转支持）/（支持+转支持+不支持），初判不支持不计入分母。
> 「族级」= 与已数值实证项共享同一 AOT/JIT 模块与内核契约（同模块入口变体），
> 变体级数值对拍未单独执行（注明）。

## 逐项清单（按模块）

### attention wrappers（5 项）

| API | 状态 | 验证 / 原因 |
|---|---|---|
| BatchDecodeWithPagedKVCacheWrapper | 支持 ✅ | decode 7 case（f16/bf16 × hd64/128/256 × 满/部分页）；轨 2 厂商 bit-exact |
| BatchPrefillWithRaggedKVCacheWrapper | 支持 ✅ | prefill ragged 7 case（hd64/128/192+128/256，causal/非/不等长）；轨 2 bit-exact |
| BatchPrefillWithPagedKVCacheWrapper | 支持 ✅ | prefill paged 2 case；轨 2 bit-exact |
| BatchMLAPagedAttentionWrapper | 支持 ✅ | MLA 2 case（f16/bf16，q_nope/q_pe + ckv/kpe）；轨 2 bit-exact |
| BatchDecodeMlaWithPagedKVCacheWrapper | 初判不支持 ⏳ | 探针定界中（probe_api_wrappers.py）；MLA kernel 面已实证，decode 侧 wrapper 契约待验证 |

### sparse / gemm（2 项）

| API | 状态 | 验证 / 原因 |
|---|---|---|
| BlockSparseAttentionWrapper | 初判不支持 ⏳ | 探针定界中；底层 batch_decode/prefill + segment_packbits 已实证，编排层契约待验证 |
| SegmentGEMMWrapper | 初判不支持 ⏳ | 探针定界中；sm90/sm100 路径不在构建面（PORT-DIFF §5），非 sm90 路径待验证 |

### activation / norm（7 项）

| API | 状态 | 验证 / 原因 |
|---|---|---|
| silu_and_mul / gelu_and_mul / gelu_tanh_and_mul | 支持 ✅ ×3 | 3 case ≤2.4e-4；轨 2 bit-exact |
| rmsnorm / fused_add_rmsnorm / gemma_rmsnorm | 支持 ✅ ×3 | 3 case ≤1.6e-2（bf16）；轨 2 bit-exact |
| gemma_fused_add_rmsnorm | 支持 ✅ | test_api_surface（x+=r 后 gemma-rmsnorm 参考） |

### rope（10 项）

| API | 状态 | 验证 / 原因 |
|---|---|---|
| apply_rope_with_cos_sin_cache | 支持 ✅ | 9.7e-4；轨 2 bit-exact |
| apply_rope_with_cos_sin_cache_inplace | 支持 ✅（族级） | 同 AOT rope 模块；上项数值已实证 |
| apply_rope / apply_rope_inplace | 支持 ✅ ×2 | test_api_surface：out-of-place==in-place 逐位一致 + 有限性 |
| apply_rope_pos_ids / apply_rope_pos_ids_inplace | 支持 ✅ ×2（族级） | 同 apply_rope 内核（pos_ids 参数形态变体） |
| apply_llama31_rope / _inplace | 支持 ✅ ×2 | test_api_surface：一致 + 有限 + 调度区别于 plain rope |
| apply_llama31_rope_pos_ids / _pos_ids_inplace | 支持 ✅ ×2（族级） | 同 apply_llama31_rope 内核（pos_ids 形态变体） |

### sampling（11 项）

| API | 状态 | 验证 / 原因 |
|---|---|---|
| softmax | 支持 ✅ | sft_softmax 2.98e-8 vs torch |
| sampling_from_probs | 支持 ✅ | sft_probs_determinism（有效类别 + 确定性复现） |
| top_k_sampling_from_probs / top_p_sampling_from_probs | 支持 ✅ ×2 | 支持集契约 viol=0 + success=1.00 + repro |
| min_p_sampling_from_probs | 支持 ✅ | 支持集 probs≥min_p·max viol=0 |
| top_k_top_p_sampling_from_logits / _from_probs | 支持 ✅ ×2 | top-k ∩ top-p 支持集契约 viol=0 |
| top_k_renorm_probs / top_p_renorm_probs | 支持 ✅ ×2 | 确定性对拍 ≤1e-4 |
| top_k_mask_logits | 支持 ✅ | top-k 保留 + 其余 -inf |
| chain_speculative_sampling | 支持 ✅ | shape (B,NS+1) + token 范围 [-1,V) 契约 |

### quantization / page / cascade（9 项）

| API | 状态 | 验证 / 原因 |
|---|---|---|
| packbits / segment_packbits | 支持 ✅ ×2 | roundtrip 0 误差；gate OK；软件位操作 |
| append_paged_kv_cache | 支持 ✅ | test_api_surface：append 回读 0 误差 |
| append_paged_mla_kv_cache | 支持 ✅（族级） | MLA 页式 cache 契约经 BatchMLAPagedAttentionWrapper 实证；薄封装 |
| get_batch_indices_positions / get_seq_lens | 支持 ✅ ×2 | test_api_surface round-trip |
| merge_state / merge_state_in_place | 支持 ✅ ×2 | log2 基加权合并参考对拍（in_place 为同内核变体） |
| merge_states | 初判不支持 ⏳ | 开放项 KI-FI-07（log2 基确认；随机输入偏差 0.205 待定性） |

### GDN（4 项，本移植新增面，上游 v0.2.6 无）

| API | 状态 | 验证 / 原因 |
|---|---|---|
| gated_delta_rule_decode | 支持 ✅ | 原生 AOT kernel：有限值 + state 原地更新；轨 2 厂商一致 |
| gated_delta_rule_decode_pretranspose / gated_delta_rule_mtp | 支持 ✅ ×2（族级） | 同 AOT gdn_decode 模块；上项已实证 |
| chunk_gated_delta_rule | 不支持 ❌ | fi 原生后端输出非有限（厂商参照 identical → kernel 缺陷/门控，KI-FI-08）；fla 后端需另装包（本环境 SKIP） |

### fused_moe / jit（2 项）

| API | 状态 | 验证 / 原因 |
|---|---|---|
| cutlass_fused_moe | 不支持 ❌ | sm80 路径 kernel 缺陷（fp16 偏差 ~5.3e4 / fp8 权重 0.305 / fp8 输入策略拒绝），厂商参照同缺陷（KI-FI-05） |
| jit（模块） | 支持 ✅ | JIT 编译链实证：fp8_e4m3 decode JIT 编译→tvm-ffi 加载→运行 8.7e-4；htcore1000/1500/1600 变体 |

## 汇总

| 状态 | 数量 | 占比 |
|---|---|---|
| 支持 ✅ | 44 | 88.0% |
| 不支持 ❌ | 2 | 4.0% |
| 初判不支持 ⏳ | 4 | 8.0% |
| **合计** | **50** | 100% |

**函数 API 覆盖率 = 44/(44+2) = 95.7%**（不含初判不支持 4 项）。

> 初判不支持 4 项（BatchDecodeMlaWithPagedKVCacheWrapper / BlockSparseAttentionWrapper /
> SegmentGEMMWrapper / merge_states）待深挖方向：探针定界（前 3 项）+ KI-FI-07 定性
> （merge_states）。探针定界后更新本表与覆盖率。
> 不支持 2 项原因具体：chunk_gated_delta_rule（fi kernel 缺陷厂商一致 + fla 路由缺包）、
> cutlass_fused_moe（sm80 kernel 缺陷厂商一致 + 策略门控）。
