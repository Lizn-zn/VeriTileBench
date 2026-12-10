# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.CrossEntropyOps.RoundedFP

- **结论：证明。** `specification equivalenceForward` 与 `specification equivalenceBackward`，直接对应两个公开题。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。正反向两对各自启动同一个 program `(row, block)`，带运行时 smoothing、lse_square_scale、logit_scale 与 total_classes 标量；IO 与 RealCorrect 相同；admissible 保留旧正向定理的块大小与输出分离条件，反向无额外条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数证明两对单 program 源码等价。
- **证明路线：** [RoundedExecution.lean](RoundedExecution.lean) 与 [RoundedSafety.lean](RoundedSafety.lean) 重放实际源码的全部分支及 ABI，包括 logit scale、split 中不写 z-loss、signed label 和 ignored。原 Legacy 的 `SourcePair.same_run/same_safe` 给任意 backend 下整数索引交换；`of_one_program` 将原版实际安全、成功执行及原 IO raw frame 转用于候选。没有把旧 defaultPrecision 后端的输出当作真实舍入执行。
- **范围：** 保留公开指定的单次 row/block program、原运行时参数和全部输出掩码。无新增数值条件，两个 `legal_inputs_*` 提供承认整表的标准输入；公开定理及见证均接受 `#axiomsClean` 检查。未提供 GPU 加速计时。
