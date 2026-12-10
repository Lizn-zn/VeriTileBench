# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.CrossEntropy2.RoundedFP

- **结论：证明。** `specification equivalenceForward` 与 `specification equivalenceBackward`，直接对应两个公开题。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。正反向两对各自启动同一个 program `(row, block)`，带运行时 smoothing、lse_square_scale、logit_scale 与 total_classes 标量；IO 与 RealCorrect 相同；admissible 保留旧正向定理的块大小与输出分离条件，反向无额外条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数证明两对单 program 源码等价。
- **证明路线：** [RoundedExecution.lean](RoundedExecution.lean) 与 [RoundedSafety.lean](RoundedSafety.lean) 直接重放实际 kernel 的 runtime ABI、logit scale、owns-target、ignored、smoothing 与 split 分支，证明安全执行和 LSE/loss/z-loss（以及 masked gradient）完整写回 frame。复用 Legacy 的 `SourcePair.same_run/same_safe` 严格整数索引交换，使用 `of_one_program` 连接公开题面。不将旧 defaultPrecision 后端视为当前实际 backend。
- **范围：** 保留单 program `(row,block)` 及原公开的正向分离条件、反向掩码。无新增数值条件；两个 `legal_inputs_*` 提供整表标准合法输入见证；公开定理和见证均接受 `#axiomsClean` 检查。未提供 GPU 加速计时。
