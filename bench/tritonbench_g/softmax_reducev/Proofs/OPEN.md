# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 batch × head grid 上以任意顺序启动所有 program；IO 为有符号长度与起点、token 位置、按长度激活的 logits 与 V，以及输出；admissible 保留旧定理的长度匹配条件（旧定理的工作集顺序由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP 图模型与任意 profile 下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
