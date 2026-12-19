# flashinfer-mars

## 概述

FlashInfer 是 LLM 推理内核库（FlashAttention / PageAttention / fused-MoE / sampling 等），为大模型推理服务提供高性能注意力与配套算子内核。本仓库是其 **Mars HTHPCC（hpcc）源码移植版**：保持 FlashInfer 算法与 Python 接口，完成到 hpcc 工具链（`htcc` 编译器 + `cu-bridge` CUDA 兼容层）的适配——CUTLASS 后端替换为 hcTlass、FFI 采用 tvm-ffi、AOT 预编译内核与 JIT 运行时编译双路径，并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[flashinfer-ai/flashinfer](https://github.com/flashinfer-ai/flashinfer)（Apache-2.0）。
> **Mars 版本**：`flashinfer0.2.6-hpcc3.10.2.6` ——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：

- decode / prefill attention：paged / ragged KV cache，fa2 后端，head_dim 64/128/192+128/256，fp16/bf16
- MLA paged attention（q_nope/q_pe + ckv/kpe cache）
- GDN decode（原生 AOT kernel，state 原地更新）与 chunk 后端路由（fi/fla）
- 功能算子：activation（silu/gelu/gelu_tanh）、norm（rms/fused_add/gemma）、rope、sampling（top_k_renorm 等）、packbits/segment_packbits（int4 位打包面）
- fp8_e4m3 KV decode（软件路径：dequant→FP16 语义，非原生 FP8）
- AOT 预编译内核矩阵（79 模块、多架构 fatbin）+ JIT 运行时编译双路径（tvm-ffi 加载）
- vLLM-mars 调用面全覆盖（BatchDecode/BatchPrefill paged+ragged wrapper 与 `_get_range_buf`）

**不支持 / 已知限制**（细节见 [AGENTS.md](AGENTS.md)）：

- 无 fa3/sm90 路径（attention 仅 fa2 后端）
- FP8/FP4 非硬件支持：fp8_e4m3 KV prefill 运行时门控；cutlass_fused_moe sm80 路径输出 NaN（上游 kernel 缺陷，与硬件精度支持无关）
- `single_prefill_*` 源路径破损（请用 `BatchPrefillWith*` 系列）
- LSE 返回 log2 基（vs 上游自然对数；跨库交换需换算）
- INT4（AWQ/W4A16/GPTQ-INT4）为硬件原生支持；本包 int4 面 = packbits 位打包工具

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.2.6 | 当前版本线（基线） |
| `0.2.6` | 0.2.6 | 版本分支（与 main 同内容） |

## 编译

前置条件：hpcc SDK（含 cu-bridge 兼容层）+ Python 3.12 venv（mars torch / ninja / apache-tvm-ffi）；完整环境、包装目录与实机注意事项见 [AGENTS.md](AGENTS.md)。

```bash
export HPCC_PATH=/opt/hpcc CUDA_HOME=$HOME/fa-cudir
export PATH=$HOME/fa-cudir/bin:$PATH PYTORCH_NVCC=$HOME/fa-cudir/bin/nvcc CXX=g++
export TORCH_CUDA_ARCH_LIST=8.0 MAX_JOBS=16
python scripts/build_aot.py --out-dir aot-ops   # AOT 内核矩阵（cu-bridge → htcc）
python -m pip wheel --no-build-isolation --no-deps -w dist .
```

## 验证

```bash
python tests/run_suite.py    # 双轨验证：torch 参考 + 厂商参照对比 + 量化门控探针
```

测试条件：Mars GPU 真卡；decode/prefill attention 与功能算子同 torch 参考在精度内一致，与厂商参照 wheel 同输入逐位一致（24/24 可比用例）。硬件精度支持口径（FP64/FP32/TF32/FP16/BF16/INT8 + INT4 原生；FP8/FP4 非硬件支持）与门控实测表见 [AGENTS.md](AGENTS.md) §7。

## 运行

```bash
pip install dist/flashinfer-*.whl
```

- Demo 案例：见 `tests/`（decode/prefill/MLA/GDN/功能算子用法与双轨验证套件）
- 模型：vLLM-mars 集成（attention 后端）；GDN chunk 默认路由在低 capability 下需另装 flash-linear-attention 包
- 算子性能：未基准（正确性优先）；JIT 运行时编译缓存于 `~/.cache/flashinfer/<arch>/`

## Release 情况

各版本以 tag 发布，预编译 wheel 见附件；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（Apache-2.0）。若本项目对您的研究有帮助，请引用原始工作：

```bibtex
@article{flashinfer,
  title  = {FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving},
  author = {FlashInfer team},
  journal = {github.com/flashinfer-ai/flashinfer},
  year   = {2025}
}
```

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.