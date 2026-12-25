# PORT-HISTORY — 版本移植记录（flashinfer-mars）

> 表格化逐版本记录（`mars-hpcc-github` §6A.11）。SDK 版本与 mars 版本标识允许
> 出现在本目录（§6A.5）；README 禁 SDK 版本号。

## 版本移植记录

| 日期 | 上游版本/基线 | SDK 版本 | 适配改动 | 性能优化项 | 真卡验证结论 | 对应分支/tag |
|---|---|---|---|---|---|---|
| 2026-12-19 | flashinfer v0.2.6（孤儿单提交基线） | 3.10.2.6 | CUTLASS→hcTlass（3rdparty 头文件子集 + wheel data/cutlass 映射）；cpp_extension pybind→tvm-ffi（`*_binding.cu` 替换 `*_pybind.cu`，`tvm_ffi.load_module` 加载）；nvcc→cucc→htcc（cu-bridge 包装 + fa-cudir lib64 符号链接 + hpcc 设备 flags）；htcore 多架构 AOT fatbin（79 模块 × htcore1000/1500/1600，`scripts/build_aot.py` 分组构建）；fa2 后端主路径（无 sm90/fa3）；GDN 新增面（上游无） | —（首版无优化台账；基线建立见 PERF.md） | 双轨验证：轨 1 torch 参考主路径全过（decode/prefill/MLA/functional/fp8-decode/JIT）；轨 2 厂商 oracle 24/24 可比用例 bit-exact；AOT 79/79 源码重建；禁串审计通过 | main + 0.2.6（tag v0.2.6） |
| 2026-12-25 | 同上（HEAD 096c086 不变） | 3.10.2.6 | **KI-FI-01 修复**：`flashinfer/jit/core.py` `_preload_cu_bridge_runtime()`（RTLD_GLOBAL 预加载 libruntime_cu.so + libhpcc_mathlib_host.so，修 AOT/JIT 产物 dlopen/PLT 符号缺口）；**测试闭环入仓**：`mars/tests/`（run_all.sh 一键 runner + 双轨套件 + AOT fatbin/tvm-ffi FFI/扩展采样/API 面五新套件）；`mars/` 目录规范化（docs/reports/benchmarks/PERF/QUICK_START/ENV/PROMPT/samples/scripts）；README 中英双版十节 | PERF 基线建立（flashinfer vs FA2-mars 同口径，HCFLASH 等价参照） | 全功能套件真机复跑通过（58+ 项，含新套件）；数值与 12-19 基线一致；runner 可复现门禁实跑确认 | main（增量提交）+ 0.2.6（同步） |

## 转支持记录（`mars-hpcc-github` §5A 机制）

| 项名 | 初判日期/版本 | 转支持日期/版本 | 根因 | 适配方案 | 验证结果 | 提交 |
|---|---|---|---|---|---|---|
| （暂无） | — | — | — | — | — | — |

> 说明：本轮无「初判不支持→转支持」项。门控观察项（fp8 prefill trap、fused_moe NaN、
> GDN chunk fi 非有限）为硬件门控/上游缺陷定界，非移植能力缺口转支持；登记见
> `mars/reports/` 四态清单与 KNOWN-ISSUES。

## 反哺去向（§0.10 追溯，与 KNOWN-ISSUES 末表互链）

- 2026-12-25：KI-FI-01/02（cu-bridge 加载符号缺口 + JIT 链接三件）→ ② 平台经验 →
  `mars-hpcc-offline-build` 已知坑 + `mars-hpcc-flashinfer` 移植经验（项目技能稿
  `flashinfer-mars-work/skill-update-SKILL.md`，双写由 lead 执行）。
- 2026-12-25：runner 观察项预期登记机制（OBSERVE 表）→ ③ 规范建议 →
  `mars-hpcc-github`（记录待审批，不各自为政）。
