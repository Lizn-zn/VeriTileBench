# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedRecurrentRetention.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整前向或反向三轴 grid：一次 launch 启动全部 program，带运行时 scale 参数（旧 job 的 scale 是算术模型对 DK 的取值，这里作为 Ext 参数任意）与寄存器清空；IO 逐字复制旧窗口与按 mode/seed/final 的掩码；admissible 为旧定理的 s.Admitted。旧定理中的 PlanBinding（归约计划）属于规则，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意算术模型、归约计划绑定、可选通道与任意输入标签，在 s.Admitted 下证明完整前向/反向 grid 等价，只改变自然数键掩码比较的方向。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
