# AGENTS.md — flashinfer-mars

> 面向 AI agent 与开发者：本仓库是什么、如何编译与测试、迁移概要，以及实机关键坑。
> 本文件不含厂商源码细节与运维凭据。

## 1. 仓库概述

- **项目**：FlashInfer（LLM 推理内核库），内部版本线 **0.2.6**（见 `version.txt`）。
- **Mars 版本**：`flashinfer0.2.6-hpcc3.10.2.6`（wheel 本地版本段同此标识）。
- **目标栈**：Mars HTHPCC（hpcc），GPU 架构 `htcore1000` / `htcore1500` / `htcore1600`
  （AOT fatbin 多架构，不同世代编译目标；设备泛称 Mars GPU）。
- **迁移概要**：以上游 v0.2.6 为基线的源码移植，非二进制重打包。核心适配：
  - CUTLASS → **hcTlass**（HPCC CUTLASS 端口，`3rdparty/hcTlass/`）；
  - torch.utils.cpp_extension pybind FFI → **tvm-ffi**（`apache-tvm-ffi` 运行时依赖，
    `tvm_ffi.load_module` 加载 AOT/JIT 产物）；
  - 编译链 `nvcc → cucc → htcc`（cu-bridge），设备端宏 `USE_HPCC`、
    `-D__FAST_HALF_CVT__`、`-mllvm -marsgpu-disable-bsm-offset=0` 等由 JIT/AOT 公共
    flags 注入（`flashinfer/jit/core.py`）；
  - 内核按 htcore 架构实例化（`*_htcore1000.cuh` / `*_htcore1500.cuh` 等原生 kernel 头），
    attention 主路径为 fa2 后端（无 sm90/fa3 路径）。
- **分支**：`main`（基线）+ `0.2.6`（版本分支）。

## 2. 迁移规则与工具（固化在技能，本文件不赘列）

- **转换 CLI**：`mars-hpcc-convert` 技能（scan / apply / verify）。
- **离线真机构建**：`mars-hpcc-offline-build` 技能（cu-bridge 包装、venv、真卡验证）。
- **发布规范**：`mars-hpcc-github` 技能（孤儿单提交、禁串审计、README/AGENTS 模板）。

## 3. 目录结构

- `flashinfer/` — Python 包（API 层 + `jit/` JIT 编译驱动 + `triton/` Triton 内核 + `comm/`）。
- `csrc/` — CUDA/C++ 内核源码与 JIT 模板（`.cu` / `.jinja` / binding）。
- `include/flashinfer/` — C++ 头（attention kernel、htcore 原生 kernel 头、utils）。
- `3rdparty/hcTlass/` — hcTlass（HPCC CUTLASS 端口）头文件子集（`include/` + `tools/util/include/`）。
- `scripts/build_aot.py` — AOT 内核矩阵分组构建驱动（本仓新增，替代上游散步骤）。
- `setup.py` / `custom_backend.py` / `pyproject.toml` — 构建系统（custom_backend 暂存
  aot-ops → wheel；版本由 `FLASHINFER_HPCC_VERSION` env 生成 mars 标识）。
- `version.txt` — 上游版本（0.2.6）。
- `mars/tests/` — 功能测试闭环（一键 runner `run_all.sh` + 双轨套件 + AOT fatbin/
  tvm-ffi FFI/扩展采样/API 面套件 + 门控观察项；详见 §6 与 `mars/reports/`）。
- `mars/` — 移植新增文件总目录（docs/reports/benchmarks/PERF/QUICK_START/ENV/
  PROMPT/samples/scripts；见 `mars/README.md`）。
- `src/` — 上游原生 C++ benchmark/test 源（非 wheel 内容，需单独构建）。
- `aot-ops/`（构建产物，gitignore）— AOT `.so` 矩阵，wheel 打包进 `flashinfer/data/aot/`。

## 4. 构建指南

### 4.1 前置（SDK / torch / 工具链）

- hpcc SDK（`/opt/hpcc`，含 `tools/cu-bridge`）。
- Python 3.12 venv：torch（mars 构建）、ninja、setuptools、wheel、packaging、
  `apache-tvm-ffi`（<0.2，≥0.1.6）。
- cu-bridge 包装目录 `$HOME/fa-cudir`：
  - `bin/nvcc`、`bin/gnu` → `exec /opt/hpcc/tools/cu-bridge/bin/cucc "$@"`
    （SDK 自带 `gnu` 损坏、`bin/nvcc` 缺失，必须自建包装器）；
  - `include/` → cu-bridge 头目录软链（含 `__macro_htcc.h`、`cuda_fp16.h`）；
  - `lib64/` 链接符号链接（g++ 直链 `.so` 时解析 `-l` 依赖；SONAME 机制保证产物
    NEEDED 仍为 `libhcruntime.so` 等真实库名）：
    - `libcudart.so → /opt/hpcc/lib64/libhcruntime.so`
    - `libcuda.so → /opt/hpcc/lib64/libruntime_cu.so`
    - `libhctlassEx.so → /opt/hpcc/lib64/libhctlassEx.so`（fused_moe 链接需要）

### 4.2 环境变量（完整 export 块）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir
export PATH=$HOME/fa-cudir/bin:$HOME/fa-venv/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export LIBRARY_PATH=$HOME/fa-cudir/lib64   # JIT 链接期 -lcudart 解析（必需，KI-FI-02）
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc
export CXX=g++ CC=gcc
export CUCC_TARGETS=htcore1000,htcore1500,htcore1600
export TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=16
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export PYTHONPATH=$HOME/fi-deps   # tvm_ffi（若不在 venv 内）
export FLASHINFER_HPCC_VERSION=3.10.2.6   # wheel 版本标识
```

### 4.3 构建步骤

```bash
# 1) AOT 内核矩阵（分组构建：functional → mla → decode → prefill；
#    单 spec 失败自动降级逐 spec 重试，不中断全场）
python scripts/build_aot.py --out-dir aot-ops
# 2) wheel（custom_backend 自动暂存 aot-ops → flashinfer/data/aot）
python -m pip wheel --no-build-isolation --no-deps -w dist .
# 3) 安装验证
pip install --no-index --find-links dist dist/flashinfer-*.whl
```

产物：`flashinfer-0.2.6+flashinfer0.2.6-hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
（纯 Python 前端 + `flashinfer/data/{aot,csrc,include,cutlass}` 打包；AOT `.so` 约 349MB（htcore1000/1500/1600 三架构），
wheel 约 140MB）。

### 4.4 资源提示

- AOT 全矩阵（79 模块）实机约 15–25 分钟（MAX_JOBS=16）；GDN/sampling 模块编译最重。
- 单 batch_prefill 模块含多 htcore 架构变体（`--offload-arch=htcore1000/1500/1600`），
  内存充足时并行；低内存机降 MAX_JOBS。
- JIT 运行时编译缓存于 `~/.cache/flashinfer/<arch>/`（AOT 未覆盖的配置触发）。

## 5. 已知问题与规避（实机编译/运行总结）

1. **mars torch H2D 布局 bug**：CPU 上生成的 **首维为 1 的 4D 张量**（fp16/bf16/fp32 均现）
   经 `.to("cuda")` 后 stride 变为转置布局（值正确、物理布局错）→ 依赖连续布局的 kernel
   读越界 → device trap（Memory violation）。**规避**：张量直接在 CUDA 上生成，或传输后
   `.contiguous()`。本仓 mars/tests/ 已全量加固。调用方（vLLM 等）若遇 attention 随机 trap 先查此项。
2. **g++ 直链 `-lcudart/-lcuda/-lhctlassEx`**：ninja link 规则用 `$cxx`（g++）直链，绕过
   cu-bridge 的 `-l` 翻译 → 需 4.1 的 `fa-cudir/lib64` 符号链接（SONAME 机制保证产物
   NEEDED 正确）。
3. **decode/paged wrapper 的 indices 语义**：`indptr` 以**页**为单位索引 `indices`
   （每页一个条目，上游契约）；部分文档串标注的 `[qo_indptr[-1]]`（token 数）具误导性——
   按 token 数填会导致读越界 trap 或结果错误。
4. **`single_prefill_*` 路径源码破损**：`prefill.cuh` 的 SinglePrefill kernel 引用
   `KTraits::KV_THR_LAYOUT_ROW/COL`，而 htcore KernelTraits 无此成员 → 编译失败。
   上游该路径在移植树中已注释（AOT 矩阵亦不含）。**规避**：用 `BatchPrefillWith*` 系列。
5. **`cutlass_fused_moe(output=None)` 崩溃**：sm80 路径的 output 自动分配被注释，
   `output=None` 时参数 #0 为 None → tvm-ffi 类型错误。**规避**：显式传 `output` 张量。
6. **spdlog 未随仓**：`flashinfer/logging.h` 依赖 spdlog，但无任何 csrc 引用它；
   JIT include 路径含缺失的 spdlog 目录时 gcc 静默忽略。无需 vendoring。
7. **htcc 工具链约束**（继承自栈级知识）：inline asm 仅 32 位整型寄存器约束；
   无 PTX 指令级翻译（mma.sync/wgmma/TMA 拒绝）——本仓内核均为 htcc 可编译子集
   （hcTlass + htcore 原生 kernel），JIT 路径实测可编译 htcore1000/1500/1600 变体。
8. **AOT/JIT 产物加载符号缺口（KI-FI-01，2026-12-25 修复）**：ninja link 只记录
   libhcruntime.so 为 NEEDED；cu-bridge 设备宿主桩的 `wcuda*` 符号（libruntime_cu.so）
   与 hcTlass 宿主数学 `hc_math_func_host_*`（libhpcc_mathlib_host.so）未链接 →
   dlopen 报 undefined symbol 或首调用 PLT lazy 绑定失败（按模块随机崩是此缺口指纹；
   torch 虽加载两库但 RTLD_LOCAL 不救）。**修复**：`flashinfer/jit/core.py`
   `_preload_cu_bridge_runtime()` 在 `tvm_ffi.load_module` 前 RTLD_GLOBAL 预加载两库
   （幂等；库缺失 no-op）。详见 `mars/docs/KNOWN-ISSUES.md` KI-FI-01。
9. **JIT 复现三件（KI-FI-02）**：`PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc` +
   `CUDA_HOME=$HOME/fa-cudir` + `LIBRARY_PATH=$HOME/fa-cudir/lib64`——缺任一即 JIT
   构建失败（cu-bridge 原生目录无 lib64/，libcudart.so 仅在包装目录）。

## 6. 验证状态（真卡已完成）

### 6.1 当前验证（2026-12-25 功能测试闭环，runner 可复现）

一键入口：`bash mars/tests/run_all.sh`（GPU1 + flock 排队 + HPCC_PATH 自动 export +
相对路径自检；环境探针 → track 1 → track 2）。**Runner 可复现门禁**：本节宣称的
结论由入库 runner 实跑复现（2026-12-25 实跑确认，rc=0）。

**track 1（torch 参考套件）：58/64 PASS，rc=0**（每 case 独立子进程防 trap 污染；
64 = attention 33 + AOT 4 + FFI 5 + 采样 8 + API 面 6 + 门控 8；非 PASS 6 项 =
2 SKIP + 2 文档化 FAIL + 2 门控 trap，均 OBSERVE 登记非回归）：
- attention 内核族（decode/prefill ragged+paged/MLA，f16/bf16 × hd64/128/256/192+128）
  全数 PASS，max_diff ≤1.8e-3（fp16 2e-2 / bf16 3e-2 容差内），数值与 12-19 基线一致；
- fp8_e4m3 KV decode（JIT 模块，vs 反量化参考）8.7e-4 PASS；
- AOT fatbin 套件 4/4：清单 79/79（32 prefill + 32 decode + 2 mla + 13 functional）、
  8 样本 htcore1000/1500/1600 三架构标记、AOT 加载运行、JIT 回退（条件用例 SKIP
  除非 FI_TEST_JIT=1）；
- tvm-ffi FFI 套件 5/5：导入（0.1.11+mars）、Device('hpcc')/kDLHPCC=19、load_module、
  torch→DLPack→htcc kernel→torch roundtrip（1.5e-4）、bf16 DLPack（2.9e-4）；
- 扩展采样套件 8/8：softmax 3.0e-8、top-k/top-p/min-p/top-k+top-p 支持集契约
  viol=0 + success=1.00 + 确定性复现、top_k_mask -inf 语义；
- API 面套件 6/6：rope 变体一致性（out-of-place==in-place 逐位）、gemma_fused_add
  （0.0155）、cascade merge_state（log2 基，4.6e-4/2.4e-7）、page append 回读 0 误差、
  chain_speculative_sampling 契约（shape/范围/计数）；
- 功能算子（activation/norm/rope/packbits/merge_states/GDN）按 §6.4 表；
- SKIP 2 项（条件注释）：gdn_chunk 默认后端（fla 缺包）、aot_jit_fallback
  （FI_TEST_JIT 未设）；文档化 FAIL 2 项（OBSERVE 预期登记，非回归）：
  gdn_chunk fi 非有限（厂商一致）、merge_states 开放项（§7）。

**门控观察项（OBSERVE 预期登记）**：gate_fp8_kv_decode OK（1.45e-3）、
gate_fp8_kv_prefill(_paged) trap（预期 CRASH/ERROR，htcore1600 世代能力）、
gate_moe_fp16/fp8w BROKEN（厂商一致 kernel 缺陷）、gate_moe_fp8_input GATED
（策略门控）、gate_packbits/segment_packbits OK。

**track 2（厂商 oracle bit 对拍）**：厂商参照 wheel 同套件同输入 dump 对比，
可比用例 **bit-exact（max_diff=0，torch.equal 逐位一致）**——decode/prefill
（ragged+paged 全 head_dim）/MLA/rope/norm/merge_states/activation 逐位复现厂商
预编译内核；单侧缺失项记 N/A 不计分母。

✅ AOT 79/79 模块（htcore1000/1500/1600 三架构 fatbin）；JIT 链实证
（fp8_e4m3 decode 编译→tvm-ffi 加载→运行）；**KI-FI-01 加载符号缺口修复**
（`flashinfer/jit/core.py` RTLD_GLOBAL 预加载 libruntime_cu + libhpcc_mathlib_host，
见 §5.8 与 `mars/docs/KNOWN-ISSUES.md`）。

### 6.2 测试覆盖明细

- **覆盖率清单（四态摘要）**：`mars/reports/ops-coverage.md`（算子 18/23，78.3%）、
  `mars/reports/api-coverage.md`（函数 API 44/46，95.7%）——均不含初判不支持项；
  转支持本轮无。
- **逐项明细**：`mars/docs/ops-surface.md`（attention 内核族 9 项 + 功能算子 19 项）、
  `mars/docs/api-surface.md`（50 顶层导出逐项）。
- **复现入口**：`mars/tests/run_all.sh`（一键）；单套件/单 case 直跑见
  `mars/QUICK_START.md` §2；wrapper 探针 `mars/tests/probe_api_wrappers.py`。
- **README「功能」节结论与清单一致**（算子 78.3% / API 95.7%，不含初判）。

### 6.3 审计记录

| 日期 | 场景 | 对象 | 结论 | 命中/误报定性 | 处理 |
|---|---|---|---|---|---|
| 2026-12-25 | 全树红线（audit.sh） | 工作树（含 mars/ 新增） | 初扫 2 真命中 → 修复 | ① AGENTS.md X 系 GPU 型号（§0.6 全树禁）→ 泛称化；② README.md mars 版本标识含 SDK 版本号（§5.2）→ 重写十节去标识。复扫又见 README 架构编号（htcore*，§0.6 README 禁）与本表自引用型号串 → 均已修复（README 架构编号移 QUICK_START/AGENTS；审计记录去型号字面） | 终扫 AUDIT PASS（2026-12-25 收尾，六项检查零真命中） |
| 2026-12-25 | README.orig.md 禁串 | 上游 README 备份 | PASS | 上游 NVIDIA 口径版本号（cu126/torch2.6/架构列表）非 Mars SDK 版本/型号，不触红线 | 放行（上游原文备份） |
| 2026-12-31 | README 对齐（老板对齐令 item 105 批） | README.md / README_CN.md（双语十节） | AUDIT PASS | 红线模式 4 处定性：①② 编译例 SDK 版本串占位行（`FLASHINFER_HPCC_VERSION`）——取证 setup.py 有 fallback 非构建必要 → 按判例清理（标识与完整 export 块本文件 §1/§4.2 在案）；③④ `HTHPCC SDK ≥ 最低约束` 两处 = §5.2 例外①豁免保留。大段散文（概述/功能节）→ 序号化；bullet 清单非散文保留。CN 版核验=完整翻译非摘要 | 修复入 PR（不自行合并，报协调器） |

### 6.4 历史基线（2026-12-19 双轨验证，保留追溯）

双轨验证（`mars/tests/run_suite.py`，每 case 独立子进程防 trap 污染；本移植 wheel 与
厂商参照 wheel 同跑同输入，**两侧结果逐项一致**——非 PASS 项均为测试代码缺陷或
文档化门控，两侧 identical）：

**轨 1（torch 参考，本移植 wheel）— 主路径全数通过**（初跑 32/42，测试代码缺陷修复后
重跑补齐；余量为门控观察项/开放项，非移植缺陷）：

| 用例 | max_diff | 容差 | 结果 |
|---|---|---|---|
| decode paged f16 hd128 B=1/B=4 满页 | 1.2e-4 | 2e-2 | ✅ |
| decode paged bf16 hd128 B=4 满页 | 9.7e-4 | 3e-2 | ✅ |
| decode paged f16 hd128 B=4 部分页 [16,32,8,48] | 2.4e-4 | 2e-2 | ✅ |
| decode paged f16 hd64 / hd256 | 1.2e-4 | 2e-2 | ✅ |
| decode paged bf16 hd128 B=8 混合 | 1.8e-3 | 3e-2 | ✅ |
| fp8_e4m3 KV decode（vs 反量化参考，软件路径） | 8.7e-4 | 2e-2 | ✅ |
| prefill ragged f16 hd128 causal B=3 | 4.1e-4 | 2e-2 | ✅ |
| prefill ragged bf16 hd128 causal | 3.9e-3 | 3e-2 | ✅ |
| prefill ragged f16 hd128 非 causal / hd64 / hd256 / hd192v128 / 不等长 | ≤4.7e-4 | 2e-2 | ✅ |
| prefill paged f16 hd128 B=2 / bf16 B=1 部分页 | ≤7.1e-4 | 2e-2/3e-2 | ✅ |
| activation silu/gelu/gelu_tanh | ≤1.2e-4 | 2e-2 | ✅ |
| norm rms/fused_add/gemma bf16 | ≤1.6e-2 | 3e-2 | ✅ |
| sampling top_k_renorm（确定性） | 6e-8 | 1e-5 | ✅ |
| packbits roundtrip / segment_packbits | 0 / OK | — | ✅ |
| MLA f16 / bf16（q_nope/q_pe + ckv/kpe cache） | 2.7e-4 / 2.2e-3 | 2e-2/3e-2 | ✅ |
| GDN decode（原生 AOT kernel，state 原地更新） | 有限值 + state 更新 | — | ✅ |
| rope apply_rope_with_cos_sin_cache（neo/x） | 9.7e-4 | 2e-2 | ✅ |
| merge_states（lse log2 基确认） | 见 §7 开放项 | — | ⚠️ |
| GDN chunk（fi 原生后端，head_size=128） | 两侧同输出非有限值 | — | ⚠️ 门控观察 |
| gdn_chunk 默认后端 | SKIP（需 fla 包，cap<8.6 默认路由） | — | ⏭️ |
| fp8_e4m3 KV prefill（ragged/paged 门控探针） | 运行时 trap（两侧一致） | — | ❌ 门控观察 |

**轨 2（厂商 oracle）**：厂商参照 wheel 同套件同输入，输出 dump 对比 **24/24 可比用例
bit-exact（max_diff=0，torch.equal 逐位一致）**——decode/prefill（ragged+paged 全 head_dim）/
MLA/rope/norm/merge_states/activation 全部逐位复现厂商预编译内核。另 2 项为对比伪差异
（act_silu 测试未设种子致输入不同；gdn_chunk fi 两侧同输出 NaN）。非 PASS 项两侧 identical，
无 wheel 分歧信号。

✅ AOT 79/79 模块从源码重建成功（functional 13 + mla 2 + decode 32 + prefill 32，
含 htcore1000/1500/1600 三架构 fatbin；实机 22 分钟，MAX_JOBS=16）。
✅ wheel 构建/安装/导入通过；JIT 运行时编译路径实测可用（htcore1000/1500/1600 变体，
强制 AOT 缺失配置触发 JIT 编译→加载→运行全链路验证）。
✅ 产物禁串审计通过（树文本 + wheel 内全部 .so 二进制 strings 扫描，子串级）。

## 7. 已知限制 / 边界（调用方须知）

**硬件精度支持（规格表定论）**：FP64 / FP32 / TF32 / FP16 / BF16 / INT8，另有 INT4 4-bit
量化格式（AWQ / W4A16 / GPTQ-INT4）原生可用 —— **FP8 / FP4 非硬件支持**。因此本移植的
fp8/fp4 相关路径只能是软件仿真（dequant→FP16 MMA + FP32 累加，sageattention-mars 先例）
或诚实门控（htcore1600 世代专属原生路径），不存在原生 FP8 硬件加速；int4 为硬件原生支持。

**量化/硬件门控实测**（探针见 `mars/tests/test_quant_gating.py`）：

| 路径 | 状态 | 说明 |
|---|---|---|
| fp16/bf16 decode（paged） | ✅ 可用 | AOT，max_diff ~1e-4 |
| fp16/bf16 prefill（ragged/paged） | ✅ 可用 | AOT，head_dim 64/128/192+128/256 |
| fp8_e4m3 KV decode | ✅ 可用（软件路径） | JIT 模块运行，vs 反量化参考 8.7e-4——dequant→FP16 语义，**非原生 FP8**（硬件无 FP8） |
| fp8_e4m3 KV prefill（ragged+paged） | ❌ 运行时 trap | JIT 模块编译成功（`__hpcc_fp8_e4m3` kernel），运行时 Memory Violation trap（ragged/paged、causal/非 causal 均现）；原生 FP8 prefill 为 htcore1600 世代能力 |
| cutlass_fused_moe fp16 | ❌ 输出 NaN | sm80 路径 kernel 输出非有限值（fp16 即现，与 FP8 硬件支持无关的 kernel 缺陷） |
| cutlass_fused_moe fp8 权重 | ❌ 输出非有限 | 同上 |
| cutlass_fused_moe fp8 输入 | ⛔ 显式拒绝 | sm80 路径 NotImplementedError（策略门控，非缺陷） |
| packbits / segment_packbits | ✅ 可用 | 软件位操作（int 打包/反打包），硬件无关 |
| INT8 | ✅ 规格内 | 栈级 htc_mma 16x16x16i8 可用（32i8 为更高世代） |
| int4（AWQ/W4A16/GPTQ-INT4） | ✅ 硬件原生支持 | flashinfer 的 int4 面 = packbits/segment_packbits 位打包工具（软件实现，已验证）；本移植面无专用 int4 attention kernel |
| fp4 / NVFP4 | ⛔ 非硬件支持 + 不在移植面 | 硬件规格外；上游 fp4_quantization 未随移植保留 |

**其他边界**：
- **无 fa3/sm90 路径**：attention 仅 fa2 后端（AOT 矩阵无 sm90 模块；sm90 源码在树内
  但不在构建面）。
- **LSE 语义**：返回 log2-base LSE（vs 上游 natural-log）；merge/DCP 合并使用相对权重
  时常数偏移可消，跨库交换 LSE 需换算。
- **merge_states 输入契约**：`(v[S,num_states,H,D], s[S,num_states,H])` 跨 state 维合并。
- **rope**：`apply_rope_with_cos_sin_cache(positions, query, key, head_size, cos_sin_cache,
  is_neox)`，query/key 为 flatten 的 `[nnz, heads*head_size]`，cache 为 `[max_len, rotary_dim]`
  fp32（前半 cos 后半 sin）。
- **GDN**（`chunk_gated_delta_rule` / `gated_delta_rule_decode*`）：varlen 模式必须传
  `cu_seqlens`；本移植新增面（上游 v0.2.6 无），验证以厂商 oracle 对比为准。
- **MLA**：`BatchMLAPagedAttentionWrapper.run(q_nope, q_pe, ckv_cache, kpe_cache)`，
  cache 布局 `[num_pages, page_size, 1, dim]`（NHD、单 KV 头）。
- **非连续输入**：见 §5.1（H2D bug）——attention kernel 对非连续 KV 会 trap 而非报错。
- **merge_states 开放项**：log2 基 LSE 语义经确定性探针确认（权重=2^s，三例精确吻合）；
  随机输入下与参考存在偏差（max 0.205 / mean 0.018），进一步定性待 GPU 时间窗。
  vLLM 路径影响低（vllm_mars 使用自带 merge_attn_states kernel）。
- **GDN 后端路由**：`FLASHINFER_GDN_PREFILL_BACKEND` env（`fi`=原生 / `fla`=flash-linear-attention
  包）；capability < 8.6 默认路由 fla（需另装 fla 包）；原生 fi 路径要求 head_size=128。

## 8. 相关技能

- `mars-hpcc-convert` / `mars-hpcc-offline-build` / `mars-hpcc-github` /
  `mars-hpcc-audit` / `mars-hpcc-flashinfer`（项目专属）/
  `mars-hpcc-tvm-ffi`（FFI 配对）/ `mars-hpcc-flash-attention`（fa2 后端背景）/
  `mars-hpcc-dev-frameworks`（hcTriton/hcPyTorch 背景）/ `mars-hpcc-dev-cpp` /
  `mars-hpcc-gpu-specs`（htcore 架构/warp64 背景）。
  （技能仅名字，不随仓推送。）
