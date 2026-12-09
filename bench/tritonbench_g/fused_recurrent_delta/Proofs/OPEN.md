# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedRecurrentDelta.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动所选正向或反向 kernel 的同一个 program `(bh, iv)`，带运行时 scale；IO 与 RealCorrect 相同；admissible 无额外条件，与旧定理一致。旧定理里的原生指令与路由属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生字指令与给定路由下证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
