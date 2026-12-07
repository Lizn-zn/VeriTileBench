# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LogsumexpFwd.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 (行, 块) grid 上以任意顺序启动所有 program，并传入运行时 scale；IO 为输入矩阵与每块 scratch 结果；旧的 jobs 置换条件由 launch 语义吸收，无额外 admissible 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意 engine 与覆盖完整 grid 的 jobs 置换证明两份程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
