# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.VarLenCopy.RoundedFP

- **结论：证明。** `specification equivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`pid` 为自由参数，两侧只启动该 program（axis 0）；IO 为现有单 kernel IO 中该 program 的窗口（经 `ukernelWindows` 与 `ofAlgorithmAt` 转换；元数据在 `pid` 处读取），源与目标按 FP32、元数据按有符号整数存储；admissible 为公开 IO 的元数据域（长度与非空时的起点与段 `a` 一致）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空假设表下证明两份完整源码对任意状态成功并逐单元一致。
- **证明路线：** 直接复用 `FPExecution.kernel_results` 的两份实际源码成功执行、统一终态及 frame。沿用 Legacy 的 `KernelFP.Ready`、`body_ready`、`body_equivalence` 证明签名整数迭代的 TraceSafe，以 `PublicIO.metadataDomain` 和公开 InBounds 推出有效地址，应用 `RoundedKernelPair.of_one_program`。
- **范围：** 只比较选定 pid 的单段 program；保留 signed length 非正时 starts 不受约束的范围，无新增数值条件。`legal_inputs` 给出整张表准入和标准界内的长度 1 输入。公开结论及见证通过 `#axiomsClean`。未提供 GPU 加速计时。
