# KNOWN-ISSUES — 已知问题与规避（flashinfer-mars）

> 集中记录「现象 → 根因 → 规避 → 影响版本 → 是否上游缺陷 → 状态」
> （`mars-hpcc-github` §6A.11）。与「不支持项」（能力缺口，见 `mars/reports/`）分开。
> 实机编译/运行踩坑另见根目录 AGENTS.md §5。

## KI-FI-01 AOT/JIT 产物加载缺 cu-bridge 宿主符号（2026-12-25 定界并修复）

- **现象**：`tvm_ffi.load_module` 加载 AOT `.so` 报
  `undefined symbol: __wcuda_version_internal__`（dlopen eager 解析失败）；
  修复预加载后 decode 类模块首调用报
  `symbol lookup error: undefined symbol: _Z21hc_math_func_host_maxji`
  （PLT lazy 绑定失败，进程 abort）。prefill/functional 模块不受影响
  （代码路径不引用缺失符号集）。
- **根因**：ninja link 规则（`g++ $in -shared -L$cuda_home/lib64 -lcudart`）只把
  `libhcruntime.so` 记为 NEEDED；cu-bridge 设备宿主桩引用的 `wcuda*` 符号由
  `libruntime_cu.so` 提供、hcTlass 宿主数学 `hc_math_func_host_*` 由
  `libhpcc_mathlib_host.so` 提供，两者均未链接进产物。torch（mars 构建）在 CUDA
  初始化时加载两库但为 RTLD_LOCAL，不救模块 dlopen。**对照证据（2026-12-25）**：
  厂商参照 wheel 的 AOT `.so` NEEDED 含完整链接集（libruntime_cu.so +
  libhpcc_mathlib_host.so + libToolsExt_cu/libhcToolsExt/libhccompiler 等），其
  core.py 无预加载亦干净加载——确证缺口在**移植构建面**（ninja ldflags 未含完整
  SDK 宿主库集），非平台/厂商问题。
- **规避/修复**：`flashinfer/jit/core.py` `_preload_cu_bridge_runtime()`——
  `build_and_load()` 在 `tvm_ffi.load_module` 前以 RTLD_GLOBAL 预加载
  `$HPCC_PATH/{lib64,lib}/libruntime_cu.so` 与 `libhpcc_mathlib_host.so`
  （幂等；库缺失 no-op）。AOT/JIT 两路径同受其益。
- **验证**：2026-12-25 真机全功能套件复跑——decode/prefill/MLA/functional/
  fp8-decode（JIT）全数通过，数值与 2026-12-19 基线一致（如 dec_f16_hd128
  max_diff 1.16e-4、fp8_dec 8.7e-4）。
- **影响版本**：0.2.6 线全量 AOT/JIT 产物（构建口径未变即复现）。
- **是否上游缺陷**：否——移植构建面缺口（link flags 未含 cu-bridge 宿主库）。
- **状态**：已修复（运行时预加载）。构建面加固（link flags 补 `-lcuda` 等使
  NEEDED 完整）为可选后续项——需重编 79 模块，预加载方案已覆盖正确性。

## KI-FI-02 JIT 复现的链接环境三件（2026-12-25 定界）

- **现象**：JIT 模块（如 fp8_e4m3 decode，AOT 矩阵不含）构建失败：
  `ninja: ... /home/test/fa-cudir/bin/cucc: not found`（exit 127）或
  `cannot find -lcudart`。
- **根因**：ninja 规则 `nvcc = $PYTORCH_NVCC 或 $cuda_home/bin/cucc`、
  `ldflags = -shared -L$cuda_home/lib64 -lcudart`；cu-bridge 目录只有 `lib/`
  （无 `lib64/`），`libcudart.so` 仅存在于 cu-bridge 包装目录 `fa-cudir/lib64`。
- **规避**（复现口径，固化于 `mars/tests/run_suite.py` build_env 与
  `mars/tests/run_all.sh`）：
  `PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc` + `CUDA_HOME=$HOME/fa-cudir` +
  `LIBRARY_PATH=$HOME/fa-cudir/lib64`。
- **影响版本**：0.2.6 线 JIT 路径。
- **是否上游缺陷**：否——cu-bridge 目录布局与包装约定（AGENTS.md §4）。
- **状态**：已规避（测试环境固化）。

## KI-FI-03 mars torch H2D 首维为 1 的 4D 张量布局 bug（栈级，继承）

- **现象**：CPU 生成的首维为 1 的 4D 张量（fp16/bf16/fp32 均现）`.to("cuda")` 后
  stride 变转置布局（值正确、物理布局错）→ 依赖连续布局的 kernel 读越界 →
  device trap（Memory violation）。
- **根因**：mars torch H2D 拷贝路径缺陷（栈级，非本仓）。
- **规避**：张量直接在 CUDA 上生成，或传输后 `.contiguous()`。本仓 tests/ 已全量
  加固；调用方（vLLM 等）遇 attention 随机 trap 先查此项。
- **影响版本**：mars torch 全版本（当前 2.13 线复现）。
- **是否上游缺陷**：否（平台 torch 构建缺陷）。
- **状态**：已规避（测试加固 + 调用方文档）。

## KI-FI-04 fp8_e4m3 KV prefill 运行时 trap（htcore1600 世代能力门控）

- **现象**：fp8_e4m3 KV prefill（ragged/paged、causal/非 causal 均现）JIT 模块编译
  成功（`__hpcc_fp8_e4m3` kernel），运行时 Memory Violation trap；厂商参照 wheel
  同输入同 trap（两侧一致，无 wheel 分歧信号）。
- **根因**：原生 FP8 prefill 为 htcore1600 世代能力；当前硬件（htcore1000）无
  原生 FP8（硬件规格：FP64/FP32/TF32/FP16/BF16/INT8 + INT4 量化）。
- **规避**：fp8 仅用 decode 软件路径（dequant→FP16 语义，验证通过 8.7e-4）；
  prefill 用 fp16/bf16。
- **影响版本**：0.2.6 线（htcore1000/1500 设备）。
- **是否上游缺陷**：否——硬件门控（诚实门控，非缺陷）。
- **状态**：已定界（门控观察项，runner 登记预期 CRASH）。

## KI-FI-05 cutlass_fused_moe sm80 路径输出 NaN（上游 kernel 缺陷）

- **现象**：`cutlass_fused_moe` fp16 权重输出非有限值（fp16 即现）；fp8 权重同；
  fp8 输入显式拒绝（NotImplementedError，策略门控）。厂商参照 wheel 同输出。
- **根因**：sm80 路径 kernel 缺陷（与 FP8 硬件支持无关；厂商预编译内核同缺陷）。
- **规避**：不用 cutlass_fused_moe；MoE 走框架侧实现。
- **影响版本**：0.2.6 线。
- **是否上游缺陷**：是（上游 sm80 kernel 缺陷，厂商参照同现）。
- **状态**：已定界（门控观察项，runner 登记预期 gate=BROKEN/GATED）。

## KI-FI-06 `single_prefill_*` 源路径破损（上游移植树注释）

- **现象**：`prefill.cuh` 的 SinglePrefill kernel 引用 `KTraits::KV_THR_LAYOUT_ROW/COL`，
  htcore KernelTraits 无此成员 → 编译失败。
- **根因**：htcore traits 面与上游 sm80 traits 面差异；上游该路径在移植树已注释
  （`flashinfer/aot.py` gen_single_prefill/decode 调用注释，AOT 矩阵不含）。
- **规避**：用 `BatchPrefillWith*` / `BatchDecodeWith*` 系列（功能等价，已验证）。
- **影响版本**：0.2.6 线。
- **是否上游缺陷**：否——移植裁剪（能力面收缩，README 特性节注明）。
- **状态**：已规避（AOT/JIT 均不引用该路径）。

## KI-FI-07 merge_states 随机输入偏差（开放项，待深挖）

- **现象**：`merge_states(v, s)`（log2 基 LSE 语义经确定性探针确认：权重=2^s 三例
  精确吻合）；随机输入下与 naive 参考偏差 max 0.205 / mean 0.018。
- **根因**：待定（候选：kernel 归约序 vs 参考、LSE 基转换细节、数值容差口径）。
- **规避**：vLLM 路径影响低（vllm_mars 使用自带 merge_attn_states kernel）；
  需要精确合并时用确定性输入或框架侧合并。
- **影响版本**：0.2.6 线。
- **是否上游缺陷**：待定。
- **状态**：待深挖（runner 登记预期 FAIL=文档化开放项，恶化才记回归）。

## KI-FI-08 GDN chunk fi 原生后端输出非有限（门控观察，厂商一致）

- **现象**：`chunk_gated_delta_rule`（`FLASHINFER_GDN_PREFILL_BACKEND=fi`，
  head_size=128）输出非有限值；厂商参照 wheel 同输入同输出（两侧 identical）。
- **根因**：待定（fi 原生 chunk 后端 kernel 缺陷或门控；厂商同现 → 非移植分歧）。
- **规避**：GDN chunk 用 fla 后端（需另装 flash-linear-attention 包；
  capability < 8.6 默认路由 fla）；GDN decode 原生 AOT kernel 验证通过。
- **影响版本**：0.2.6 线。
- **是否上游缺陷**：待定（厂商参照同现）。
- **状态**：门控观察（runner 登记预期 FAIL=文档化行为）。

## KI-FI-09 decode/paged wrapper indices 页单位语义（文档易误）

- **现象**：`indptr` 以**页**为单位索引 `indices`（每页一个条目，上游契约）；
  部分文档串标注 `[qo_indptr[-1]]`（token 数）具误导性——按 token 数填会读越界
  trap 或结果错误。
- **规避**：按页单位填 indices（本仓 tests `page_indices_for` 为正确范例）。
- **影响版本**：0.2.6 线（上游契约继承）。
- **是否上游缺陷**：否——文档标注问题。
- **状态**：已规避（测试范例 + AGENTS §5.3）。

## 反哺去向（`mars-hpcc-github` §0.10 追溯）

| 日期 | 条目 | 类别 | 目标技能 | 摘要 |
|---|---|---|---|---|
| 2026-12-25 | KI-FI-01 AOT/JIT 加载符号缺口 + 预加载修复 | ② 平台经验 | `mars-hpcc-offline-build`（已知坑）/ `mars-hpcc-flashinfer` | cu-bridge 链产物 NEEDED 缺 libruntime_cu/libhpcc_mathlib_host → RTLD_GLOBAL 预加载修复；JIT 复现三件（PYTORCH_NVCC/CUDA_HOME/LIBRARY_PATH） |
| 2026-12-25 | KI-FI-02 JIT 链接环境三件 | ② 平台经验 | `mars-hpcc-offline-build` | 同上（cu-bridge lib/ vs lib64/ 布局 + libcudart.so 仅在包装目录） |
| 2026-12-25 | 功能测试闭环口径（runner 观察项预期登记机制） | ③ 规范建议 | `mars-hpcc-github`（记录，待审批） | OBSERVE 预期状态登记：文档化行为不计回归、恶化才记——四态清单与 runner 门禁的衔接范式 |
