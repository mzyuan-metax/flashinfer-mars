# mars/docs — 项目文档索引（flashinfer-mars）

> `mars-hpcc-github` §6A.11：与移植项目相关的详细文档统一存此。

| 文件 | 内容 |
|---|---|
| [PORT-DIFF.md](PORT-DIFF.md) | 相对上游 v0.2.6 的移植差异清单（CUTLASS→hcTlass / tvm-ffi / cu-bridge 编译链 / htcore AOT fatbin / 裁剪与新增面 / 加载符号缺口修复） |
| [PORT-HISTORY.md](PORT-HISTORY.md) | 版本移植记录（表格化）+ 转支持记录 + 反哺去向 |
| [KNOWN-ISSUES.md](KNOWN-ISSUES.md) | 已知问题与规避（现象→根因→规避→影响版本→是否上游缺陷→状态） |
| [UPSTREAM-TRACK.md](UPSTREAM-TRACK.md) | 上游 main/tag 同步追踪与取舍 |
| [api-surface.md](api-surface.md) | 函数 API 逐项清单（50 个顶层导出 + 模块面，四态） |
| [ops-surface.md](ops-surface.md) | 算子/内核族逐项清单（attention 内核族 + 功能算子，四态） |

## 与 mars/reports/ 的分工

- `mars/reports/`：**覆盖率摘要**（五类覆盖清单的总结 + 覆盖率结论，README「功能」节引用）。
- `mars/docs/`：**逐项明细清单**（本目录 api-surface / ops-surface）+ 移植过程文档。

## 测试脚本用法

见 [../tests/](../tests/)（`run_all.sh` 一键入口；各套件文件头有条件说明）与
根目录 AGENTS.md §6「测试覆盖明细」。
