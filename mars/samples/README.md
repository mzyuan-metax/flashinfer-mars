# mars/samples — Demo 案例总述（flashinfer-mars）

> 一案例一文件夹（`mars-hpcc-github` §6A.10）：可运行入口 + 输入数据 + 运行结果
> + 案例 README。案例真实可运行、可复现（固定种子/确定性）。

## 案例清单

| 案例 | 说明 | 运行方式 |
|---|---|---|
| [mini_attention_demo/](mini_attention_demo/) | 两段式 attention 内核面演示：prefill（ragged causal）+ decode（paged KV），vs torch SDPA 参考对拍 | `CUDA_VISIBLE_DEVICES=1 python mini_attention_demo/run_demo.py` |

## 运行前提

- 真机 Mars GPU + 本仓 wheel 已安装（AOT 内核在位；案例全部走 AOT，无需 JIT）。
- 环境口径见 [../ENV.md](../ENV.md)（HPCC_PATH / LD_LIBRARY_PATH 等）。
- 各案例文件夹自带 README（运行说明 + 预期输出 + 真机运行记录 results/）。

## 与测试套件的关系

samples 是「能跑通的演示案例」（面向使用者）；`mars/tests/` 是「功能测试闭环」
（面向验证门禁，含数值契约/门控/四态清单）。两者共享内核面但目的不同。
