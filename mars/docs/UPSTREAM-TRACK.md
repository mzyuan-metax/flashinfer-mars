# UPSTREAM-TRACK — 上游同步追踪（flashinfer-mars）

> 记录官方上游 main / tag 的新版本追踪与取舍（`mars-hpcc-github` §6A.17）。
> 服务 main 跟官方 main 的长期迭代，以及版本分支的 tag 移植决策。

## 追踪记录

| 日期 | 上游 commit/tag | 本次同步/取舍 | 对拍结论 | 对应分支 |
|---|---|---|---|---|
| 2026-12-19 | v0.2.6（tag，基线导入） | 孤儿单提交基线导入；sm90/fa3、single_prefill/decode、fp4_quantization、composable_kernels 等裁剪（PORT-DIFF §5/§6） | 双轨验证通过（轨 2 厂商 oracle 24/24 bit-exact） | main + 0.2.6 |
| 2026-12-25 | v0.2.6（复核，无新上游动作） | 无上游同步；本轮为功能测试闭环 + KI-FI-01 修复 + mars/ 规范化（增量提交） | 全功能套件真机复跑通过；数值与 12-19 基线一致 | main（+ 0.2.6 同步） |

## 追踪口径

- **main 分支**：跟官方 main；同步新上游后，main 上的适配/优化提交重放到新基线
  （基线导入孤儿单提交 + 优化增量提交，`mars-hpcc-github` §1A）。
- **版本分支（0.2.6）**：承载该上游版本的适配/优化；不自动跟进上游新 tag
  （tag 分支不自动移植，需用户指明目标）。
- **上游新版本评估入口**：`flashinfer/aot.py` AOT 矩阵生成参数（head_dim 组合、
  dtype、sliding window、logits soft cap）+ `csrc/` 新增 kernel 面；移植评估重点：
  htcc 可编译子集（无 PTX 指令级构造）、hcTlass 能力对应面、htcore 架构实例化。

## 上游候选（未执行，待用户指明）

- 上游 v0.2.6 之后的 tag（v0.2.x / v0.3.x 线）：未移植、未评估——按 §1A
  「tag 分支不自动移植」纪律，需用户明确目标 tag 后再启动。
