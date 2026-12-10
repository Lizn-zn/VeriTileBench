# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.GegluTanhTriton.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program（BLOCK_SIZE=128）；IO 与 RealCorrect 相同：A、B 行与（反向时）上游梯度，正向输出 C，反向原地写回 A、B；admissible 无额外条件。旧陈述只比较单个 program 的整块内存，这里扩展为完整 grid。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对单个 program 证明两份源码在有类型内存上等价，不假设任何浮点改写。
- **证明路线：** of_strict_launches 对完整 grid 两侧任意独立 serialization；从实际 ofJobs program 列表恢复 pid（该 launch 无额外 arguments），复用 PublicIO.implements 和 Grid.whole 的不重复行 invariant，使 in-place backward 的 A/B 读写仍使用同一初始输入。所有实际 load、tanh 和 literal precision 保留，两个 Boolean 方向均证明。

- **验证范围：** `#axiomsClean equivalence` 及合法输入见证均通过标准公理审计；未新增规则和公开假设。没有 GPU 加速计时。
