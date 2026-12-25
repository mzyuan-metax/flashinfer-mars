# PORT-DIFF — 相对上游 v0.2.6 的移植差异清单

> 人可读的移植差异清单（`mars-hpcc-github` §6A.11）。基线：上游
> [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) tag **v0.2.6**
> （Apache-2.0）。差异统计以 `diff -rq <上游树> <本仓树>` 实测为准
> （2026-12-25 复核，与 HEAD 096c086 对应树一致）。
>
> 总览：**修改 118 文件**（csrc 45 / include 41 / flashinfer 27 / 构建与文档 5）；
> **删除 68 文件**（上游 CI/治理 + pybind 绑定 + 未用 3rdparty）；
> **新增 73 文件**（hcTlass 头文件子集 + tvm-ffi 绑定 + htcore 原生 kernel 头 + GDN 新增面 + 构建驱动）。

## 1. CUTLASS → hcTlass 替换

- **3rdparty**：上游 `3rdparty/cutlass`（submodule）→ 本仓 `3rdparty/hcTlass/`
  （HPCC CUTLASS 端口头文件子集：`include/` + `tools/util/include/`）。
  随仓提交（非 submodule），JIT/AOT include 路径统一指向 hcTlass。
- **wheel 打包映射**：`custom_backend.py` 将 `3rdparty/hcTlass` 软链为
  `flashinfer/data/cutlass`（JIT 编译器的 include 路径名保持 `cutlass`，
  内容即 hcTlass——`flashinfer/jit/env.py` 的 `CUTLASS_INCLUDE_DIRS` 相应分支）。
- **删除的上游 3rdparty**：`cutlass` / `spdlog` / `googletest` / `nvbench` /
  `composable_kernels`（spdlog 无 csrc 引用，JIT include 路径容忍缺失目录；
  googletest/nvbench 属上游 C++ 测试/benchmark 面，不进 wheel）。
- **内核实例化**：hcTlass 的 MMA/布局能力决定 kernel 可编译子集；本仓内核均为
  htcc 可编译子集（无 mma.sync/wgmma/TMA 等 PTX 指令级构造——htcc 无 PTX 指令翻译）。

## 2. FFI：torch cpp_extension pybind → tvm-ffi

- **绑定文件替换**：上游 `csrc/*_pybind.cu`（torch pybind11 绑定）删除；
  新增 `csrc/*_binding.cu`（tvm-ffi 风格 C 绑定）：
  `batch_decode_jit_binding.cu` / `batch_prefill_jit_binding.cu` /
  `batch_decode_mla_binding.cu` / `batch_mla_binding.cu` / `batch_mla_fp8_binding.cu` /
  `batch_mla_sm90_binding.cu` / `batch_prefill_sm90_jit_binding.cu` /
  `single_decode_jit_binding.cu` / `single_prefill_jit_binding.cu` /
  `single_prefill_sm90_jit_binding.cu` / `gdn_decode_jit_binding.cu` /
  `gdn_prefill_jit_binding.cu` 等。
- **加载链路**：`flashinfer/jit/core.py` 以 `tvm_ffi.load_module` 加载 AOT/JIT 产物
  （替代 torch.utils.cpp_extension 的 importlib 加载）；运行依赖 `apache-tvm-ffi`
  （≥0.1.6，<0.2；实测 0.1.11+mars）。
- **构建系统**：`setup.py` + `custom_backend.py`（PEP 517 hook）替代上游 CMake 主路径；
  `pyproject.toml` 指向 custom_backend；版本由 `FLASHINFER_HPCC_VERSION` env 生成
  mars 版本标识（`<pkg>+flashinfer<ver>-hpcc<SDK>`）。
- **hpcc 设备类型**：tvm-ffi 侧一等 `Device('hpcc')` / `DLDeviceType.kDLHPCC`
  （见 tvm-ffi-mars 仓）；torch 张量经 DLPack（kDLCUDA 族）进入 FFI，兼容断言放行。

## 3. 编译链：nvcc → cucc → htcc（cu-bridge）

- **JIT/AOT 公共 flags**（`flashinfer/jit/core.py` / `cpp_ext.py`）注入设备端宏与选项：
  `USE_HPCC`、`FLASHINFER_ENABLE_F16/BF16`、`__FAST_HALF_CVT__`、
  `-mllvm -marsgpu-disable-bsm-offset=0`、`-Xclang -menable-no-nans` 等。
- **cu-bridge 包装目录**（`$HOME/fa-cudir`，构建环境约定，见 AGENTS.md §4）：
  `bin/nvcc`、`bin/gnu` → `cucc`（SDK 自带 gnu 损坏、bin/nvcc 缺失）；
  `include/` → cu-bridge 头；`lib64/` 符号链接（`libcudart.so→libhcruntime.so`、
  `libcuda.so→libruntime_cu.so`、`libhctlassEx.so`），供 g++ 直链解析 `-l`。
- **链接缺口与运行时预加载（2026-12-25 定界并修复）**：ninja link 规则
  （`g++ $in -shared -L$cuda_home/lib64 -lcudart`）只记录 `libhcruntime.so` 为 NEEDED；
  cu-bridge 设备宿主桩引用的 `wcuda*` 符号（libruntime_cu.so 提供）与 hcTlass 宿主数学
  `hc_math_func_host_*`（libhpcc_mathlib_host.so 提供）**未记录 NEEDED** →
  AOT/JIT 产物 dlopen 报 undefined symbol（wcuda 集， eager 解析）或首次调用 PLT
  lazy 绑定失败（symbol lookup error，hc_math_func 集）。torch（mars 构建）虽在 CUDA
  初始化时加载两库，但为 RTLD_LOCAL，不救模块加载。**修复**：`flashinfer/jit/core.py`
  `_preload_cu_bridge_runtime()` 在 `tvm_ffi.load_module` 前以 RTLD_GLOBAL 预加载
  `$HPCC_PATH/{lib64,lib}/libruntime_cu.so` 与 `libhpcc_mathlib_host.so`（幂等；
  库缺失时 no-op，非 HPCC 环境保持上游行为）。AOT 与 JIT 两条加载路径同受其益。
- **JIT 链接环境要求**（复现口径）：`PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc`（ninja
  nvcc 规则入口）、`CUDA_HOME=$HOME/fa-cudir`（include/-L 解析）、
  `LIBRARY_PATH=$HOME/fa-cudir/lib64`（g++ 链接期 `-lcudart` 发现）。
- **htcc 工具链约束**（栈级，继承）：inline asm 仅 32 位整型寄存器约束；无 PTX
  指令级翻译（mma.sync/wgmma/TMA 拒绝）——本仓内核均为 htcc 可编译子集。

## 4. htcore 多架构 AOT fatbin 与原生 kernel 头

- **原生 kernel 头**（新增 `include/flashinfer/attention/`）：
  `*_kernels_htcore1000.cuh` / `*_htcore1500.cuh` / `*_htcore1600.cuh`
  （decode/prefill/mla 各架构实例化）+ `mla_utils_64b/128b/base.cuh`、
  `prefill_kernel_policy.cuh`、`prefill_utils.cuh` 等支撑头。
- **AOT 矩阵**：`scripts/build_aot.py`（本仓新增，替代上游散步骤）分组构建
  functional(13) → mla(2) → decode(32) → prefill(32) = **79 模块**，单 spec 失败
  自动降级逐 spec 重试；产物 `aot-ops/<name>/<name>.so` 经 custom_backend 暂存为
  `flashinfer/data/aot/`。每模块含 htcore1000/1500/1600 三架构 fatbin
  （`CUCC_TARGETS` 驱动 `--offload-arch`），运行时按当前设备架构选择。
- **架构实例化纪律**：换 SDK/新 GPU 世代需补对应架构实例化（技能 SDK 兼容节）。

## 5. attention 后端面：fa2 主路径（无 sm90/fa3）

- **fa2 后端为唯一 attention 路径**：AOT 矩阵无 sm90 模块；`flashinfer/aot.py` 中
  `gen_single_prefill_module` / `gen_single_decode_module` 调用注释（源码破损路径，
  见 KNOWN-ISSUES），sm90 源码在树内但不在构建面。
- **fa3/sm90 相关 csrc 保留但不编译**（`batch_mla_sm90_*` 等绑定文件存在而 AOT/JIT
  规格不引用 sm90 变体）。

## 6. 删除的上游面（68 文件）

- **CI/治理**：`.github/`（workflows/dependabot）、`.devcontainer/`、`Jenkinsfile`、
  `ci/`、`cmake/`、`.pre-commit-config.yaml`、`.gitmodules`、`CMakeLists.txt`
  （零 CI 规范，`mars-hpcc-github` §0.3）。
- **pybind 绑定**：`csrc/*_pybind.cu`（被 tvm-ffi binding 替换）。
- **未用 3rdparty**：见 §1。
- **上游 C++ 测试/benchmark 面**：部分 `src/` 与 `tests/` 上游文件不在 wheel 面
  （`src/` 保留上游原生 C++ benchmark/test 源，需单独构建，非 wheel 内容）。

## 7. 新增面（本移植新增，上游 v0.2.6 无）

- **GDN（Gated Delta Network）内核面**：`flashinfer/gdn_decode.py` / `gdn_prefill.py`
  + `csrc/gdn_decode.cu` / `gdn_prefill.cu` + 绑定 + kernel 实例化 jinja +
  `include/flashinfer/attention/` 支撑头。varlen 模式必须传 `cu_seqlens`；
  验证以厂商 oracle 对比为准（PORT-HISTORY 记录）。
- **trtllm_comm / fused_moe sm80**：`csrc/flashinfer_fused_moe_ops.cu`、
  `csrc/trtllm_allreduce_fusion.cu`、`include/flashinfer/comm/`（AOT 矩阵含
  trtllm_comm/fused_moe_sm80 模块；fused_moe sm80 路径输出 NaN，见 KNOWN-ISSUES）。
- **`include/flashinfer/flat/`、`fused_moe/`、`print.cuh`** 等支撑头。
- **`flashinfer/version.py`、`flashinfer/testing/`、`flashinfer/triton/format_conversion.py`、
  `flashinfer/jit/single_prefill_templ.py`**、`licenses/`、`scripts/build_aot.py`。
- **`mars/` 目录**：本规范全部移植新增文件（测试/文档/报告/基准/脚本）。

## 8. 修改的上游文件（118 文件中的要点）

- `flashinfer/jit/core.py` / `cpp_ext.py` / `env.py`：tvm-ffi 加载、hpcc flags、
  include 路径（hcTlass）、cu-bridge 预加载（§3）。
- `flashinfer/aot.py`：AOT 矩阵生成（fp8/fa3/single_* 路径裁剪，§5）。
- `flashinfer/activation.py` 等 API 层：htcore 适配与守护（少量）。
- `csrc/*.cu`（45 文件）/ `include/flashinfer/*.cuh`（41 文件）：htcore 内核实例化
  与 hcTlass API 适配（kernel 模板/traits/launch 配置按 htcore 能力调整）。
- `setup.py` / `pyproject.toml` / `custom_backend.py` / `.gitignore` / `README.md`：
  构建与文档面。

## 9. 红线核验口径

- 全树禁串（厂商标识/GPU 型号/SDK 版本号按 `mars-hpcc-github` §0/§5.2）以
  `scripts/audit.sh <repo>` 为准；本文件与 mars/ 文档允许 SDK 版本与架构编号
  （§6A.5），README 两版禁 SDK 版本号。
- 上游 README 备份：`mars/README.orig.md`（禁串核验后入库）。
