# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.DestindexCopyKv2.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整拷贝 grid 上以任意顺序启动所有 program；IO 与 RealCorrect 相同：FP32 payload 行与有符号目标索引，输出为散写后的行；admissible 要求目标索引非负且互不相同，并保留 RealCorrect 的宽度条件。旧陈述只比较单个 kernel 的整块内存，这里扩展为完整 grid 与公开 IO 窗口。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明两份源码在整块有类型内存上等价，不假设任何浮点改写。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
