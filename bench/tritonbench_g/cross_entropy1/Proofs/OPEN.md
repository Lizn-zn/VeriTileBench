# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.CrossEntropy1.RoundedFP

- **结论：证明。** `specification equivalenceForward`、`specification equivalenceBackward`，分别直接针对公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。正反向两对各自启动同一个 program `(row, block)`，带运行时 smoothing、lse_square_scale 与 total_classes 标量；IO 与 RealCorrect 相同；admissible 保留旧正向定理的块大小与输出分离条件，反向无额外条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数证明两对单 program 源码等价。
- **证明路线：** [RoundedExecution.lean](RoundedExecution.lean) 与 [RoundedSafety.lean](RoundedSafety.lean) 从实际源码及运行时 ABI 约束重放正反向分支，使用任意 Structural Algebra 而不是旧 native 的默认精度适配器；得到成功执行、实际写回/外部 frame 和访问安全。复用旧 `SourcePair.same_run/same_safe` 的严格整数索引交换，`of_one_program` 连接到公开独立序列化及完整观察。保留 split 模式、忽略标签及 smoothing 路径。
- **范围：** 仅原题固定的一次 program `(row, block)`；不扩展为全网格或多阶段训练调用。无新增数值条件，两个 `legal_inputs_*` 见证承认整表的舍入和可接受标准输入；两个公开结论与见证均接受 `#axiomsClean` 检查。未提供 GPU 加速计时。
