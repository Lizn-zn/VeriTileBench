# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedActivation.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整一维 grid（⌈N/B⌉ 个 program）上以任意顺序启动；IO 为整张 input、按 W 循环读取的 bias 与 x，input 原地写回；admissible 无额外条件。旧定理的加法改写域属于数值规则，不进入陈述；旧陈述只比较单个 kernel 的整块内存，这里扩展为完整 grid。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在外层加法交换规则下证明两份源码在整块内存上等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
