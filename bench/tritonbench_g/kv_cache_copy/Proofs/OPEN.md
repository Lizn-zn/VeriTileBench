# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.KvCacheCopy.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个 program `(seqPid, headPid)`；IO 与 RealCorrect 相同（这里在 Ext 上重写了同一份 copyIO 定义）：长度与块表单元、key/value 行，输出 key/value cache 块；admissible 保留 RealCorrect 的写地址唯一条件。旧陈述只比较单个 kernel 的整块内存，这里落到公开 IO 窗口。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理证明两份源码在整块内存上等价，不假设任何浮点改写。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
