# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid（每个 head 一个 program）上以任意顺序启动；IO 为 Q、K、V 与 O（可选 H）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意符号代数上、空规则集下证明两份完整 grid 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。旧证明对所有代数成立，可尝试经 RoundedStrictBridge 的严格形式迁移（需推广到多 program launch）。
