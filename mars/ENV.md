# ENV — 离线真机环境快照（flashinfer-mars）

> 真卡机环境口径集中记录（`mars-hpcc-github` §6A.14）。**不含内网 IP / 凭据 / SSH
> 密码**（红线）；与 AGENTS.md 的分工：本文件记环境**事实**，AGENTS.md 记约束、
> 踩坑与过程。设备泛称 Mars GPU（型号标识不入仓）。

## 硬件

| 项 | 值 |
|---|---|
| GPU | 2× Mars GPU（htcore1000 架构世代） |
| 显存 | 64 GB HBM2e / 卡 |
| CPU / 内存 | 128 核 / ~2 TB |
| 驱动 | Kernel Mode Driver 3.100.2（ht-smi 3.100.2） |

## 软件栈

| 项 | 值 |
|---|---|
| HTHPCC SDK | `/opt/hpcc`（3.10.2.6 线；`version.txt` 在位） |
| 编译器 | `htcc`（SDK 工具链）；`cu-bridge`：`/opt/hpcc/tools/cu-bridge`（`bin/cucc`） |
| Python | 3.12.11（venv） |
| torch | 2.13.1+torch2.13.1-hpcc3.10.2.6（mars 构建；`~/fa-venv`） |
| tvm-ffi | 0.1.11+mars3.10.2.6（`~/fi-deps`，PYTHONPATH 注入） |
| flash_attn（基准对照） | 2.6.3（FA2 mars 构建；HCFLASH 等价参照，见 PERF.md） |
| ninja | `~/fa-venv/bin/ninja`（JIT 构建需要，PATH 必含 venv bin） |

## 目录口径（真机）

| 路径 | 用途 |
|---|---|
| `/opt/hpcc` | SDK（lib64：libhcruntime / libruntime_cu / libhpcc_mathlib_host / libhctlassEx；tools/cu-bridge） |
| `$HOME/fa-cudir` | cu-bridge 包装目录（bin/nvcc+gnu→cucc；include；lib64 符号链接——QUICK_START §0） |
| `$HOME/fa-venv` | 测试 venv（torch mars 构建 + ninja） |
| `$HOME/fi-deps` | tvm_ffi（PYTHONPATH） |
| `$HOME/fi-install` | 被测 flashinfer 包（wheel 安装目录） |
| `$HOME/fi-wheels` | wheel 存档 |
| `$HOME/fi-build/flashinfer-mars` | 源码工作树（构建/测试用） |
| `~/.cache/flashinfer/<arch>/` | JIT 运行时编译缓存（arch=80，TORCH_CUDA_ARCH_LIST=8.0） |
| `$HOME/.gpu-test.lock` | GPU 测试排队锁（flock） |

## 环境变量全集（构建 + 测试）

```bash
export HPCC_PATH=/opt/hpcc
export CUDA_HOME=$HOME/fa-cudir
export PATH=$HOME/fa-cudir/bin:$HOME/fa-venv/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:$PATH
export LD_LIBRARY_PATH=/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib
export LIBRARY_PATH=$HOME/fa-cudir/lib64          # JIT 链接期 -lcudart 解析（必需）
export PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc       # ninja nvcc 规则入口（必需）
export CXX=g++ CC=gcc
export CUCC_TARGETS=htcore1000,htcore1500,htcore1600
export TORCH_CUDA_ARCH_LIST=8.0
export MAX_JOBS=16
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT=1200
export PYTHONPATH=$HOME/fi-install:$HOME/fi-deps  # 被测包 + tvm_ffi
export FLASHINFER_HPCC_VERSION=3.10.2.6           # 仅构建 wheel 时需要
```

## 依赖安装来源（离线）

- 全部依赖本地 wheelhouse 离线安装：`pip install --no-index --find-links <wheelhouse>`
  （见 `mars/scripts/install_deps.sh`）。
- torch（mars 构建）/ ninja / setuptools / wheel / packaging / `apache-tvm-ffi`；
  运行期另需 numpy（基准/测试用）。
- 测试参照：厂商参照 wheel（`$HOME/fi-wheels` 旁的 vendor 存档）用于 track 2 oracle
  对拍（可选；缺失时 runner 跳过并说明）。

## 复现要点

1. 编译/运行一律真机（本地沙箱只做编辑/git/文档）——工作区全局规则。
2. GPU 排队：`flock -w 7200 $HOME/.gpu-test.lock`；测前 `ht-smi` 查空闲、测毕复核释放。
3. 编译限核：`taskset -c 0-7 nice -n 10`（重编译场景）；AOT 全矩阵 MAX_JOBS=16 实测 22 分钟。
4. 长任务：`nohup setsid ... &` detached + 轮询（ssh 命令短小，防超时）。
