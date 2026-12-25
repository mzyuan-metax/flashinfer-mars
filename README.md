# flashinfer-mars

[中文版](README_CN.md)

## 1. Overview

FlashInfer is a kernel library for LLM serving, providing high-performance attention
kernels (FlashAttention-style decode/prefill, MLA, sparse attention) and companion
operators (fused MoE, sampling, norm, rope, quantization utilities) for large language
model inference services. This repository is its **Mars HTHPCC (hpcc) source port**:
the FlashInfer algorithms and Python interface are preserved, adapted to the hpcc
toolchain (`htcc` compiler + `cu-bridge` CUDA compatibility layer) — the CUTLASS
backend is replaced by hcTlass, FFI uses tvm-ffi, and both AOT precompiled kernels
(multi-architecture fatbin) and JIT runtime compilation are supported. Verified on
real Mars GPU hardware.

> Upstream source: [flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer) (Apache-2.0).
> Upstream README backup: [mars/README.orig.md](mars/README.orig.md).

### Versions

| Upstream version | Branch | Status | Highlights |
|---|---|---|---|
| v0.2.6 | `main` + `0.2.6` | Ported & verified | fa2 attention backend, AOT fatbin multi-arch, tvm-ffi FFI, GDN kernels |

## 2. Features

**Supported**:

- decode / prefill attention: paged & ragged KV cache, fa2 backend, head_dim
  64/128/192+128/256, fp16/bf16
- MLA paged attention (q_nope/q_pe + ckv/kpe cache)
- GDN decode (native AOT kernel, in-place state update) and chunk backend routing (fi/fla)
- Functional operators: activation (silu/gelu/gelu_tanh), norm (rms/fused_add/gemma),
  rope (full family), sampling (full family incl. top-k/top-p/min-p/speculative),
  packbits/segment_packbits (int4 bit-packing surface)
- fp8_e4m3 KV decode (software path: dequant→FP16 semantics, not native FP8)
- AOT precompiled kernel matrix (79 modules, multi-architecture fatbin) + JIT runtime
  compilation dual path (tvm-ffi loading)
- vLLM-mars integration surface (BatchDecode/BatchPrefill paged+ragged wrappers)

**Not supported / known limitations** (details in [AGENTS.md](AGENTS.md) and
[mars/reports/](mars/reports/)):

- No fa3/sm90 path (attention is fa2-backend only)
- FP8/FP4 are not hardware-supported: fp8_e4m3 KV prefill is runtime-gated
  (device trap); cutlass_fused_moe sm80 path produces divergent output (upstream
  kernel defect, vendor-identical)
- `single_prefill_*` source path is broken upstream-in-tree (use `BatchPrefillWith*`)
- LSE is returned log2-based (vs upstream natural log; convert when exchanging across libraries)
- INT4 (AWQ/W4A16/GPTQ-INT4) is hardware-native; this package's int4 surface =
  packbits bit-packing utilities

## 3. Functionality

Core capabilities: LLM inference attention (decode/prefill/MLA), fused MoE, sampling,
norm/rope/activation operators, paged KV cache management — the kernel surface for
LLM serving stacks (e.g. vLLM-mars).

**Test coverage** (real-machine verified; four-state lists in
[mars/reports/](mars/reports/), itemized in [mars/docs/](mars/docs/), reproducible
via [mars/tests/run_all.sh](mars/tests/run_all.sh)):

- Operators: 18/23 verified (coverage 78.3%, excluding 5 pending-deep-dive items);
  attention kernel family 6/8 (75.0%), functional operators 12/15 (80.0%).
  Vendor-oracle track: comparable cases **bit-exact**.
- Function API: 44/46 verified (coverage 95.7%, excluding 4 pending items) of the
  50 top-level public exports.

## 4. Prompt

```text
Maintain the flashinfer-mars repository (FlashInfer LLM inference kernel library →
Mars HTHPCC source port). Load the mars-hpcc skills first (github/offline-build/
audit + flashinfer project skill + platform skills by surface). Build and run only
on the real Mars GPU machine (air-gapped); GPU1 + flock discipline; nohup+poll for
long tasks. Functional tests: bash mars/tests/run_all.sh (one-click, dual-track).
Keep README/AGENTS/mars-docs in sync; audit before push (no vendor identifiers,
no GPU model names, no SDK versions in README).
```

Full prompt & constraints: [mars/PROMPT.md](mars/PROMPT.md).

## 5. Build

```bash
# cu-bridge wrapper dir (one-time; SDK ships no bin/nvcc)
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
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=16   # + CUCC_TARGETS (see QUICK_START)
export FLASHINFER_HPCC_VERSION=<SDK version>   # wheel version identifier

python scripts/build_aot.py --out-dir aot-ops          # AOT matrix (79 modules)
python -m pip wheel --no-build-isolation --no-deps -w dist .
pip install --no-index --find-links dist dist/flashinfer-*.whl
```

Detailed steps & environment: [mars/QUICK_START.md](mars/QUICK_START.md).

## 6. Verification

```bash
# one-click functional test runner (GPU1 + flock + auto env + dual-track)
bash mars/tests/run_all.sh
# optional: FI_TEST_GPU=0 FI_INSTALL=<dir> FI_VENDOR_INSTALL=<dir> FI_TEST_JIT=1
```

Detailed verification conditions & per-item data: [AGENTS.md](AGENTS.md) §6.

## 7. Run (Demo)

```bash
CUDA_VISIBLE_DEVICES=1 python mars/samples/mini_attention_demo/run_demo.py
```

Demo cases (one folder per case, with run notes & recorded real-machine output):
[mars/samples/README.md](mars/samples/README.md). Usage patterns:
[mars/QUICK_START.md](mars/QUICK_START.md) §3.

## 8. Requirements

- **Hardware**: Mars GPU (AOT fatbin carries multi-architecture slices; the runtime
  selects the slice matching the current device architecture).
- **Software**: HTHPCC SDK ≥ 3.10.2.6 (driver + `/opt/hpcc` toolchain incl.
  `cu-bridge`); Python 3.12.
- **Key dependencies** (exact pins: [mars/requirements.txt](mars/requirements.txt);
  installer: [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh), offline-aware):

| Dependency | Version | Notes |
|---|---|---|
| torch | 2.13 | Mars build |
| [tvm-ffi-mars](https://github.com/mzyuan-metax/tvm-ffi-mars) | 0.1.11 | FFI runtime (`apache-tvm-ffi`) |
| [flash-attention-mars](https://github.com/mzyuan-metax/flash-attention-mars) | 2.6.3 | optional, benchmark baseline only |
| numpy / ninja / filelock | 2.5 / 1.13 / ≥4.0 | runtime + JIT build |

## 9. Release

- Tag `v0.2.6` + GitHub Release with precompiled wheel attachment
  (local version segment carries the mars version identifier; see
  [AGENTS.md](AGENTS.md) §1). Releases page:
  <https://github.com/mzyuan-metax/flashinfer-mars/releases>.
- License: Apache-2.0 (upstream). Citation: see upstream README /
  [mars/README.orig.md](mars/README.orig.md) (bibtex).

## Disclaimer

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。
