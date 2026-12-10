# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.IsfiniteKernel.RoundedFP

- **结论：证明。** `specification equivalence`，直接证明公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个 program `pid`；IO 与 RealCorrect 相同：输入块与布尔分类输出块；admissible 无额外条件，与旧定理一致。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意分类函数证明两份单 program 源码等价。
- **证明路线：** 复用原 Source/IOProof 的实际源码重放和 masked scatter frame，保留 FP32 源中的两次 typed cast 以及 FP64 源中的一次 cast；配合真实 RoundedExt.backend 的 isFinite callback，总化的是原后端已有定义，而不是新增假设。分别得到两份实际 kernel 安全、成功执行与完整 tagged-memory 一致，由 `of_one_program_on` 对接公开题面。
- **范围：** 仍只比较指定 pid 的 program，保留 FP32/FP64 两个分支、signed strides、输入/输出 mask 以及外部 frame。无新增数值条件；`legal_inputs` 提供整表及标准输入非空见证；公开结论和见证均接受 `#axiomsClean` 审计。未提供 GPU 加速计时。
