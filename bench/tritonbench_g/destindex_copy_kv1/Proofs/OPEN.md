# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.DestindexCopyKv1.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整拷贝 grid 上以任意顺序启动所有 program；IO 与 RealCorrect 相同：FP32 payload 行与有符号目标索引，输出为散写后的行；admissible 要求目标索引非负且互不相同。旧陈述只比较单个 kernel 的整块内存，这里扩展为完整 grid 与公开 IO 窗口。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明两份源码在整块有类型内存上等价，不假设任何浮点改写。
- **证明路线：** 保留真实 FP32 load（不使用 rawBackend 恒等替代），改造旧 Tile/LogicalGrid/PublicIO 的源执行、读回及 frame；用 Rewrite.exec_eq 与直接候选 TraceSafe 证明任意独立完整 grid 顺序，使用公开 nonnegative/injective 目标 metadata。

- **验证范围：** `#axiomsClean equivalence` 和 `legal_inputs`；没有 GPU 加速计时。
