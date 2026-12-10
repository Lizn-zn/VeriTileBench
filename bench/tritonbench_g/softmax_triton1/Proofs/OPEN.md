# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SoftmaxTriton1.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`pid` 为自由参数，两侧只启动该行 program（axis 0）；IO 为该行按源码步长寻址的 FP32 输入与输出（`n` 及以后的 lane 不活跃），保留旧定理的一般步长与偏移；admissible 为旧定理的 0 < B。旧定理的除法位点数值条件属于规则，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意数值规则集 R 与一般步长，在 0 < B 下、于实际除法位点的 DIV-MUL-RCP 条件下证明两份源码对任意状态等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。

## 本轮公开接口/旧证明边界核对

- **当前实际 launch：**
  - `original`: `fun _ => [.at (softmax_kernel out inp ib ob ir ic orow oc n B) pid]`。
  - `candidate`: `fun _ => [.at (reciprocal_kernel out inp ib ob ir ic orow oc n B) pid]`。
- **候选源码说明（公开入口原文）：** The candidate multiplies by the reciprocal of the shared denominator.
- **保留的旧 headline：** `specification softmax_reciprocal_equiv`。它们的类型/前提见原 Legacy 文件，未改变。
- **当前未闭合义务：** 除法→乘倒数需要在实际 precision/tag、两个舍入路径和已计算的除数/倒数上实例化 DIV-MUL-RCP（含 finite/nonzero 等实际守卫）；StandardInputs 仅约束观测输入，尚未证明每个中间值满足该条件，也尚未连接实际安全/输出/frame。
- **验收状态：** 本节是按实际公开声明和旧证明接口的缺口登记，不是不能证明的形式化结论，也没有整表反例或 GPU 性能证据。未登记公开新结论。

## 实际 rounded 迁移进展（仍 OPEN）

- [RoundedBindingGap.lean](RoundedBindingGap.lean) 证明两实际第 4 条 load 是 ComputeOp.load .fp32，从 .real cell 读取；公开输入通道却是 .fp32 exact-cell，在该输入单元上实际读取 .real 缺省 payload。不能把公开逻辑输入直接替换成源码读取值。
- [RoundedConditionalMemory.lean](RoundedConditionalMemory.lean) 的 conditional_memory 对两份完整实际 source 给出成功执行及 memory 等式，条件是每个实际活跃 numerator 在规则的 finite/representable 域、分母 finite 且 nonzero。共享 Representable 模块的 rewrite_at（命名空间 RoundedExt）应用整表 DIV-MUL-RCP，而不是旧模型的假设式。原候选没有 runtime guard/fallback，公开 StandardInputs 不能直接推出这些位点条件；公开 IO 对应以及安全、frame 也尚未闭合。此为源级条件结果，不是公开条件等价或强反证。未提供 GPU 加速计时。
