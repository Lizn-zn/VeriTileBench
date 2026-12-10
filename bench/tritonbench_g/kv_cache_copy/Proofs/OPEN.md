# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.KvCacheCopy.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个 program `(seqPid, headPid)`；IO 与 RealCorrect 相同（这里在 Ext 上重写了同一份 copyIO 定义）：长度与块表单元、key/value 行，输出 key/value cache 块；admissible 保留 RealCorrect 的写地址唯一条件。旧陈述只比较单个 kernel 的整块内存，这里落到公开 IO 窗口。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明两份源码在整块内存上等价，不假设任何浮点改写。
- **证明路线：** of_one_program 对任意 seqPid/headPid 保留 ABI；用 KernelNativeResults.kernel_results 保证两侧成功、同一完整内存、外部 frame；复用原版安全证明并以完整静态循环不变式验证候选，公共 metadata 的 exact-cell 绑定保证实际地址和 IO 窗口一致。

- **验证范围：** `#axiomsClean equivalence` 及合法输入见证均通过标准公理审计；未新增规则和公开假设。没有 GPU 加速计时。
