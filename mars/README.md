# mars/ — 移植新增文件总目录（flashinfer-mars）

> 本目录存放移植新增的全部项目文件（`mars-hpcc-github` §6A.4）；源码树保持上游
> 原始结构。与根目录 README / AGENTS.md 的分工见文末。

## 目录职责

| 路径 | 职责 |
|---|---|
| [README.md](README.md) | 本文件：目录总说明 |
| [QUICK_START.md](QUICK_START.md) | 快速上手：详细编译 / 验证 / 运行步骤（根 README 三节只留代码块） |
| [ENV.md](ENV.md) | 离线真机环境快照（SDK/驱动/工具链/环境变量/目录口径；无 IP/凭据） |
| [PERF.md](PERF.md) | 性能基准与优化台账（SDK 同口径第一基线 + 真实绝对值；基线不是上限） |
| [benchmarks/](benchmarks/) | 性能基准脚本与原始结果数据（`data/` 存 JSON 原始记录） |
| [PROMPT.md](PROMPT.md) | 完整提示词（README「提示词」节入口；结构化文档，不命名"技能"） |
| [docs/](docs/) | 项目文档：[索引](docs/README.md)（PORT-DIFF / PORT-HISTORY / KNOWN-ISSUES / UPSTREAM-TRACK / 逐项清单） |
| [requirements.txt](requirements.txt) | Python 依赖单一事实源（精确版本；上游清单保留原位） |
| [reports/](reports/) | 测试报告与覆盖率清单（四态；五类覆盖中本项目涉及类别） |
| [ops/](ops/) | 算子测试脚本与算子测试报告（算子库项目类型） |
| [samples/](samples/) | Demo 案例（一案例一文件夹：入口/数据/结果/README） |
| [tests/](tests/) | 功能测试代码（入仓、可复现；`run_all.sh` 一键入口） |
| [scripts/](scripts/) | 依赖安装 / 构建 / 打包脚本（`install_deps.sh` 离线感知） |
| [README.orig.md](README.orig.md) | 上游 README 备份（禁串核验后入库） |

## 维护技能（仅名字，不随仓推送）

本目录的维护依托：`mars-hpcc-github`（目录/文档/发布规范总维护）、
`mars-hpcc-offline-build`（离线真机构建与验证）、`mars-hpcc-flashinfer`
（项目专属：移植经验/已知坑/验证口径）、`mars-hpcc-audit`（审计门禁）、
平台技能按涉及面（`mars-hpcc-dev-cpp` / `mars-hpcc-gpu-specs` /
`mars-hpcc-tvm-ffi` / `mars-hpcc-flash-attention`）。

## 与根目录 README / AGENTS.md 的分工

- **根 README.md / README_CN.md**：仓库门面（十节）——能力、入口命令、覆盖率结论；
  禁 SDK 版本号 / GPU 型号 / 厂商标识。
- **AGENTS.md**：约束、条件、过程描述的标准载体——构建细节、踩坑、验证数据、
  mars 版本标识（仓内唯一载体）、审计记录。
- **mars/**：可复现资产（测试代码/报告/基准/文档/脚本）——本目录。
