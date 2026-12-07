# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 key × time × head grid 上以任意顺序启动所有 program；IO 为七个扁平输入与三个扁平输出；无额外 admissible 条件（旧定理的 CTA 顺序参数由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意原生指令集、路由与缩放字下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
