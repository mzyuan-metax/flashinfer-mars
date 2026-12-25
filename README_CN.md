# flashinfer-mars

[English](README.md)

## 1. 概述

FlashInfer 是 LLM 推理内核库（Kernel Library for LLM Serving），为大模型推理服务
提供高性能注意力内核（FlashAttention 风格 decode/prefill、MLA、稀疏注意力）与
配套算子（fused-MoE、采样、归一化、rope、量化位工具）。本仓库是其 **Mars HTHPCC
（hpcc）源码移植版**：保持 FlashInfer 算法与 Python 接口，完成到 hpcc 工具链
（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配——CUTLASS 后端替换为 hcTlass、
FFI 采用 tvm-ffi、AOT 预编译内核（多架构 fatbin）与 JIT 运行时编译双路径，已在
真实 Mars GPU 上完成编译与功能验证。

> 上游源：[flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)（Apache-2.0）。
> 上游 README 备份：[mars/README.orig.md](mars/README.orig.md)。

### 版本

| 上游版本 | 分支 | 状态 | 要点 |
|---|---|---|---|
| v0.2.6 | `main` + `0.2.6` | 已移植并验证 | fa2 注意力后端、AOT fatbin 多架构、tvm-ffi FFI、GDN 内核 |

## 2. 特性

**支持**：

- decode / prefill attention：paged / ragged KV cache，fa2 后端，head_dim
  64/128/192+128/256，fp16/bf16
- MLA paged attention（q_nope/q_pe + ckv/kpe cache）
- GDN decode（原生 AOT kernel，state 原地更新）与 chunk 后端路由（fi/fla）
- 功能算子：activation（silu/gelu/gelu_tanh）、norm（rms/fused_add/gemma）、
  rope（全族）、sampling（全族，含 top-k/top-p/min-p/投机采样）、
  packbits/segment_packbits（int4 位打包面）
- fp8_e4m3 KV decode（软件路径：dequant→FP16 语义，非原生 FP8）
- AOT 预编译内核矩阵（79 模块、多架构 fatbin）+ JIT 运行时编译双路径（tvm-ffi 加载）
- vLLM-mars 调用面（BatchDecode/BatchPrefill paged+ragged wrapper）

**不支持 / 已知限制**（细节见 [AGENTS.md](AGENTS.md) 与
[mars/reports/](mars/reports/)）：

- 无 fa3/sm90 路径（attention 仅 fa2 后端）
- FP8/FP4 非硬件支持：fp8_e4m3 KV prefill 运行时门控（device trap）；
  cutlass_fused_moe sm80 路径输出发散（上游 kernel 缺陷，厂商参照一致）
- `single_prefill_*` 源路径破损（请用 `BatchPrefillWith*` 系列）
- LSE 返回 log2 基（vs 上游自然对数；跨库交换需换算）
- INT4（AWQ/W4A16/GPTQ-INT4）为硬件原生支持；本包 int4 面 = packbits 位打包工具

## 3. 功能

核心能力：LLM 推理注意力（decode/prefill/MLA）、fused-MoE、采样、
norm/rope/activation 算子、paged KV cache 管理——LLM 服务栈（如 vLLM-mars）
的内核面。

**测试覆盖**（真机验证；四态清单见 [mars/reports/](mars/reports/)，逐项明细见
[mars/docs/](mars/docs/)，可复现入口 [mars/tests/run_all.sh](mars/tests/run_all.sh)）：

- 算子：18/23 验证通过（覆盖率 78.3%，另有 5 项待深挖不计入）；
  attention 内核族 6/8（75.0%）、功能算子 12/15（80.0%）。
  厂商 oracle 轨：可比用例**逐位一致（bit-exact）**。
- 函数 API：50 个顶层公开导出中 44/46 验证通过（覆盖率 95.7%，另有 4 项待深挖
  不计入）。

## 4. 提示词

```text
维护 flashinfer-mars 仓库（FlashInfer LLM 推理内核库 → Mars HTHPCC 源码移植）。
先加载 mars-hpcc 技能（github/offline-build/audit + flashinfer 项目技能 + 按涉及面
的平台技能）。编译与运行一律真机（air-gapped Mars GPU 机）；GPU1 + flock 纪律；
长任务 nohup+轮询。功能测试：bash mars/tests/run_all.sh（一键、双轨）。
README/AGENTS/mars 文档保持同步；推送前审计（禁厂商标识/GPU 型号/README 禁 SDK 版本号）。
```

完整提示词与约束：[mars/PROMPT.md](mars/PROMPT.md)。

## 5. 编译

```bash
# cu-bridge 包装目录（一次性；SDK 不自带 bin/nvcc）
mkdir -p $HOME/fa-cudir/{bin,include,lib64}
printf '#!/usr/bin/env bash\nexec /opt/hpcc/tools/cu-bridge/bin/cucc "$@"\n' > $HOME/fa-cudir/bin/nvcc
chmod +x $HOME/fa-cudir/bin/nvcc && cp $HOME/fa-cudir/bin/nvcc $HOME/fa-cudir/bin/gnu
ln -s /opt/hpcc/tools/cu-bridge/include $HOME/fa-cudir/include
ln -s /opt/hpcc/lib64/libhcruntime.so  $HOME/fa-cudir/lib64/libcudart.so
ln -s /opt/hpcc/lib64/libruntime_cu.so $HOME/fa-cudir/lib64/libcuda.so
ln -s /opt/hpcc/lib64/libhctlassEx.so  $HOME/fa-cudir/lib64/libhctlassEx.so

export HPCC_PATH=/opt/hpcc CUDA_HOME=$HOME/fa-cudir
export PATH=$HOME/fa-cudir/bin:$HOME/fa-venv/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export LIBRARY_PATH=$HOME/fa-cudir/lib64 PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=16   # + CUCC_TARGETS（见 QUICK_START）
export FLASHINFER_HPCC_VERSION=<SDK 版本>   # wheel 版本标识

python scripts/build_aot.py --out-dir aot-ops          # AOT 矩阵（79 模块）
python -m pip wheel --no-build-isolation --no-deps -w dist .
pip install --no-index --find-links dist dist/flashinfer-*.whl
```

详细步骤与环境：[mars/QUICK_START.md](mars/QUICK_START.md)。

## 6. 验证

```bash
# 一键功能测试 runner（GPU1 + flock + 环境自动 export + 双轨）
bash mars/tests/run_all.sh
# 可选：FI_TEST_GPU=0 FI_INSTALL=<目录> FI_VENDOR_INSTALL=<目录> FI_TEST_JIT=1
```

详细验证条件与逐项数据：[AGENTS.md](AGENTS.md) §6。

## 7. 运行（Demo）

```bash
CUDA_VISIBLE_DEVICES=1 python mars/samples/mini_attention_demo/run_demo.py
```

Demo 案例（一案例一文件夹，含运行说明与真机结果记录）：
[mars/samples/README.md](mars/samples/README.md)。使用模式：
[mars/QUICK_START.md](mars/QUICK_START.md) §3。

## 8. Requirements

- **硬件**：Mars GPU（AOT fatbin 含多架构切片；运行时按当前设备架构选择切片）。
- **软件**：HTHPCC SDK ≥ 3.10.2.6（驱动 + `/opt/hpcc` 工具链，含 `cu-bridge`）；
  Python 3.12。
- **关键依赖**（精确版本：[mars/requirements.txt](mars/requirements.txt)；
  安装脚本：[mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)，离线感知）：

| 依赖 | 版本 | 说明 |
|---|---|---|
| torch | 2.13 | Mars 构建 |
| [tvm-ffi-mars](https://github.com/mzyuan-metax/tvm-ffi-mars) | 0.1.11 | FFI 运行时（`apache-tvm-ffi`） |
| [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) | 2.6.3 | 可选，仅基准对照 |
| numpy / ninja / filelock | 2.5 / 1.13 / ≥4.0 | 运行时 + JIT 构建 |

## 9. Release 情况

- Tag `v0.2.6` + GitHub Release 预编译 wheel 附件（本地版本段承载 mars 版本标识；
  见 [AGENTS.md](AGENTS.md) §1）。Releases 页：
  <https://github.com/mzyuan-metax/flashinfer-mars/releases>。
- 许可：Apache-2.0（上游）。引用：见上游 README /
  [mars/README.orig.md](mars/README.orig.md)（bibtex）。

## 免责声明

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。
