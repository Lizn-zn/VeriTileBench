# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.GegluTanhTriton.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program（BLOCK_SIZE=128）；IO 与 RealCorrect 相同：A、B 行与（反向时）上游梯度，正向输出 C，反向原地写回 A、B；admissible 无额外条件。旧陈述只比较单个 program 的整块内存，这里扩展为完整 grid。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对单个 program 证明两份源码在有类型内存上等价，不假设任何浮点改写。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
