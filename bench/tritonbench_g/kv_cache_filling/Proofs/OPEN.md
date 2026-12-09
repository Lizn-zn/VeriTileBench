# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.KvCacheFilling.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动所选填充 job 的同一个 program `pid`；IO 与 RealCorrect 相同；admissible 保留旧定理的请求域条件，并要求 job 属于该请求。旧定理里的原生算术与归约属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 算术与给定归约下证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
