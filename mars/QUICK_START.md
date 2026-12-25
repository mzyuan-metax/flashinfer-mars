# QUICK_START — 快速上手（flashinfer-mars）

> 根目录 README 的「编译 / 验证 / 运行」三节只保留可复制代码块；完整步骤、
> 环境参数与排错见本文件（`mars-hpcc-github` §6A.13）。

## 0. 前置

- Mars HTHPCC 设备与 SDK（`/opt/hpcc`，含 `tools/cu-bridge` 与 `htcc`）。
- Python 3.12 venv：torch（mars 构建）、ninja、setuptools、wheel、packaging、
  `apache-tvm-ffi`（≥0.1.6，<0.2）。
- cu-bridge 包装目录 `$HOME/fa-cudir`（SDK 自带 `gnu` 损坏、`bin/nvcc` 缺失，必须自建）：

```bash
mkdir -p $HOME/fa-cudir/{bin,include,lib64}
# 编译器包装（cu-bridge 真实命令是 cucc）
printf '#!/usr/bin/env bash\nexec /opt/hpcc/tools/cu-bridge/bin/cucc "$@"\n' \
    > $HOME/fa-cudir/bin/nvcc
chmod +x $HOME/fa-cudir/bin/nvcc
cp $HOME/fa-cudir/bin/nvcc $HOME/fa-cudir/bin/gnu
# 头目录（含 __macro_htcc.h、cuda_fp16.h 等 cu-bridge 头）
ln -s /opt/hpcc/tools/cu-bridge/include $HOME/fa-cudir/include
# g++ 直链 -l 解析（SONAME 机制保证产物 NEEDED 仍为真实库名）
ln -s /opt/hpcc/lib64/libhcruntime.so  $HOME/fa-cudir/lib64/libcudart.so
ln -s /opt/hpcc/lib64/libruntime_cu.so $HOME/fa-cudir/lib64/libcuda.so
ln -s /opt/hpcc/lib64/libhctlassEx.so  $HOME/fa-cudir/lib64/libhctlassEx.so
```

## 1. 编译

### 1.1 环境变量（完整 export 块）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir
export PATH=$HOME/fa-cudir/bin:$HOME/fa-venv/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export LIBRARY_PATH=$HOME/fa-cudir/lib64        # JIT 链接期 -lcudart 解析（必需）
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc     # ninja nvcc 规则入口（必需）
export CXX=g++ CC=gcc
export CUCC_TARGETS=htcore1000,htcore1500,htcore1600   # AOT fatbin 多架构
export TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=16
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export PYTHONPATH=$HOME/fi-deps                 # tvm_ffi（若不在 venv 内）
export FLASHINFER_HPCC_VERSION=3.10.2.6         # wheel 版本标识（mars 标识）
```

> **JIT 复现三件**（缺任一即 JIT 构建失败，见 KNOWN-ISSUES KI-FI-02）：
> `PYTORCH_NVCC` + `CUDA_HOME` + `LIBRARY_PATH`。

### 1.2 构建步骤

```bash
# 1) AOT 内核矩阵（分组：functional → mla → decode → prefill；79 模块，
#    单 spec 失败自动降级逐 spec 重试；实机 15–25 分钟，MAX_JOBS=16）
python scripts/build_aot.py --out-dir aot-ops
# 2) wheel（custom_backend 自动暂存 aot-ops → flashinfer/data/aot）
python -m pip wheel --no-build-isolation --no-deps -w dist .
# 3) 安装
pip install --no-index --find-links dist dist/flashinfer-*.whl
```

产物：`flashinfer-0.2.6+flashinfer0.2.6-hpcc3.10.2.6-cp312-cp312-linux_x86_64.whl`
（纯 Python 前端 + `flashinfer/data/{aot,csrc,include,cutlass}`；AOT `.so` 约 349MB
——htcore1000/1500/1600 三架构 fatbin；wheel 约 140MB）。

### 1.3 资源与排错

- AOT 全矩阵单编译单元峰值数 GB；低内存机降 `MAX_JOBS`（GDN/sampling 模块最重）。
- JIT 运行时编译缓存于 `~/.cache/flashinfer/<arch>/`（AOT 未覆盖配置触发，
  如 fp8_e4m3 decode）。
- `gnu` 包装与 `bin/nvcc` 必须指向 `cucc`（SDK 自带 gnu 损坏）。
- 加载报 `undefined symbol: __wcuda_version_internal__` / `symbol lookup error:
  ...hc_math_func_host_*`：确认 `flashinfer/jit/core.py` 的
  `_preload_cu_bridge_runtime()` 在位（KI-FI-01 修复；预加载
  libruntime_cu.so + libhpcc_mathlib_host.so）。

## 2. 验证（功能测试闭环）

```bash
# 一键 runner（GPU1 + flock 排队 + HPCC_PATH 自动 export + 双轨）
bash mars/tests/run_all.sh
# 可选参数（env 覆盖）：
#   FI_TEST_GPU=0        换卡（默认 GPU1）
#   FI_INSTALL=<dir>     被测 flashinfer 包目录（默认 ~/fi-install）
#   FI_VENDOR_INSTALL=<dir>  厂商参照 wheel 目录（track 2 对拍；缺省跳过）
#   FI_TEST_JIT=1        启用 JIT 编译链用例（aot_jit_fallback，重编译）
#   FI_REPORT_DIR=<dir>  报告输出目录（默认 /tmp/fi-test-reports）
```

runner 步骤：① 环境探针（torch/flashinfer/tvm_ffi 导入 + ht-smi 快照）→
② track 1 torch 参考套件（attention 内核族 + AOT fatbin + tvm-ffi FFI +
扩展采样 + API 面，必须全 PASS；门控探针按预期登记为观察项）→
③ track 2 厂商 oracle bit 对拍（可比用例；厂商参照缺失时跳过并说明）。

单套件直跑（调试用）：

```bash
export PYTHONPATH=<install>:<fi-deps> HPCC_PATH=/opt/hpcc CUDA_VISIBLE_DEVICES=1
python mars/tests/run_suite.py --install <install> --gpu 1 --gating \
    --report /tmp/track1.json          # 全量
python mars/tests/test_attention_ref.py --case dec_f16_hd128_b1_full   # 单 case
```

## 3. 运行（使用）

库使用（推理服务集成口径）：

```python
import torch, flashinfer
# decode：paged KV cache
ws = torch.zeros(256 * 1024 * 1024, dtype=torch.uint8, device="cuda")
w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD")
w.plan(indptr, indices, lastlen, Hq, Hk, D, page_size,
       q_data_type=torch.float16, kv_data_type=torch.float16, sm_scale=sm)
o = w.run(q, (k_cache, v_cache))
```

Demo 案例见 `mars/samples/`（一案例一文件夹，含运行说明与真机结果）。

## 4. 性能基准

```bash
CUDA_VISIBLE_DEVICES=1 python mars/benchmarks/bench_attention.py \
    --json-out mars/benchmarks/data/bench_attention.json
```

基线口径与结论见 `mars/PERF.md`（SDK 同口径第一基线；基线不是上限）。
