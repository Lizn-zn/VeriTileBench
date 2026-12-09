# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MaskedSelect.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧分别在各自配置的完整一维 grid 上以任意顺序启动所有 program（设置 num_programs）；IO 与 IO.selectionIO 相同；admissible 保留旧定理的两个配置均在 configs 中、区域分离，以及前缀计数输入与选择一致的输入域。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数与空规则集下，于精确输入格与前缀域上证明两个配置的完整调度等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
