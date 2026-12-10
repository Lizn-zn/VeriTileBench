# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RbeTritonTransformCheckedLaunch.RoundedFP

- **结论：证明完整 grid 等价。** `RoundedFP.equivalence` 直接证明原有公开命题：两侧各自独立选择完整二维 grid 的任意 serialization。
- **证明路线：** Legacy `Selected.execution` 已接到实际源码；`RoundedExecution.lean` 将 `Selected.complete` 的带类型写回证明推广到实际任意代数（不把 typed FP32 cast 当作恒等），保留原 pow、sin/cos、全部 cast、两套不同 mask、奇数尾部和 barrier。利用既有 `Source.written_readback/written_frame` 证明完整输出 cell 和 frame。
- **序列化：** `hit_unique` 从现有坐标/覆盖引理证明每个活动输出地址只能由同一个合法 pid 写入；X ≠ Y 保证其读取值始终来自相同输入。通用 `schedule_writes` 在每个实际后继状态上组成任意合法序列，`Pair.kernel_run/kernel_safe` 连接已有 mask-reuse candidate，通过 `of_strict_launches` 完成公开结论。
- **范围与公理：** 保持公开连续 FP32 IO、X ≠ Y、完整二维 grid；`legal_inputs` 给出非空标准输入及整表准入舍入。无新增数值规则，未提供 GPU 加速计时。公开定理和见证均用 `#axiomsClean`。

- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整两轴 grid 上以任意顺序启动所有 program（清空寄存器）；IO 为连续 FP32 输入与输出张量（与 rotationIO 相同）；admissible 保留旧定理的 X≠Y 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意标量运算与载体解释下，对任意合法完整调度证明两份 FP32 源码等价。
