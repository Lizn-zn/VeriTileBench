# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整三轴 grid（gx × gy × batch）上以任意顺序启动所有 program；IO 为扁平化 A、B 输入与 O 输出；无额外 admissible 条件（旧定理的顺序参数由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意标量 FMA 代数与任意合法 program 顺序下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
