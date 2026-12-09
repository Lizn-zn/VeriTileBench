# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AdamUpdateTriton.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上启动实际源码 kernel，每个 program 绑定四个运行时 FP32 标量；IO 为完整的 P、G、M 数组，P 与 M 原地更新。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在 FP32 原生字模型上、空规则集下证明两份完整 grid 源码逐字相等。
- **缺口：** 需把旧的原生字结构证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。候选只交换加法操作数，预期可由 ADD-COMMUTE 的严格形式得到。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.grid (source total n B) ((n + B - 1) / B) (arguments params)]`。
  - `candidate`: `fun _ => [.grid (commutedSource total n B) ((n + B - 1) / B) (arguments params)]`。
- **候选源码说明（公开入口原文）：** The candidate computes `grad + diff*beta2` in place of `diff*beta2 + grad`.
- **保留的旧 headline：** `specification lion_kernel_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 旧 headline 参数化了载体或运算/后端配置；需将其实例化为当前 RoundedExt.backend，核对实际 typed 指令、cast/load、dot/归约计划及 observer（以本题实际使用者为准）是否与旧执行引理一致，而不是把旧模型的 ≡[[]] 当成该 Pair 的结果。 公开含 grid/ofJobs/ofInvocations 或映射完整 program 列表的 launch 构造。of_strict_launches 已可用，但需要两侧独立任取允许的 Serialization；若旧定理仅比较同一程序顺序，须额外证明每个顺序的输出均由同一初始输入确定。 当前没有证明需要新增某条数值规则，也没有可报告的无条件反例；这条 OPEN 是尚未完成上述证明义务。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。
