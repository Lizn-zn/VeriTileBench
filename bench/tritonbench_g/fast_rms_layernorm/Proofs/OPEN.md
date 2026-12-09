# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整调度：前向为一次行 grid launch（带 `eps`）；反向在行数为 0 时不启动，否则依次为权重梯度 grid 与输入梯度行 grid（沿用旧 native IO 的 program id、numPids 与清空寄存器）；IO 为旧 native IO 的五个输入与前向/反向输出窗口；admissible 为旧定理的 native 域（反向且无行时 dw 输入为 0）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意归约拓扑 R 与 epsilon 项，在 native 域上证明完整前向/反向调度的执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => launches (Kernels.forwardRuntime h) (Kernels.weightBackward h 256) (Kernels.backward h) h backward eps`。
  - `candidate`: `fun _ => launches (Kernels.forwardRuntimeIndexCommuted h) (Kernels.weightBackward h 256) (Kernels.backwardIndexCommuted h) h backward eps`。
- **候选源码说明（公开入口原文）：** The candidate commutes the row-index product in the forward and input-gradient kernels.
- **保留的旧 headline：** `specification kernel_equivalent`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开使用 task-specific launch 构造，需查看该定义中的 program 列表、实际 pid/runtime 绑定及顺序；如果含多个 program，分别验证所有独立序列化，不能仅因 launch 列表为 singleton 就使用单 program 桥。 公开 candidate 注释所示结构改写未自动产生新数值规则义务；先证精确整数/寄存器重写及其程序连接。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
