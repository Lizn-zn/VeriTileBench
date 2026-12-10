# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.DestindexCopy.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整拷贝 grid 上以任意顺序启动所有 program；IO 与 RealCorrect 相同：FP32 payload 行与有符号目标索引，输出为散写后的行；admissible 要求目标索引非负且互不相同。旧陈述只比较单个 kernel 的整块内存，这里扩展为完整 grid 与公开 IO 窗口。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明两份源码在整块有类型内存上等价，不假设任何浮点改写。
- **证明路线：** 两份 copy_heads 源码/公开 IO/launch 与 kv1 的程序定义逐项定义相等，直接复用 kv1 的完整 rounded-grid equivalence 与合法见证。

- **验证范围：** `#axiomsClean equivalence` 和 `legal_inputs`；没有 GPU 加速计时。
