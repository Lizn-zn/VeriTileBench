# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 batch × head grid 上以任意顺序启动所有 program；IO 为有符号长度与起点、token 位置、按长度激活的 logits 与 V，以及输出；admissible 保留旧定理的长度匹配条件（旧定理的工作集顺序由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP 图模型与任意 profile 下证明两份完整 grid 程序等价。
- **证明路线：** 直接实例化 Legacy PublicIO.ordered_implements 到同一个真实 rounded backend，任意两侧 batch×head 排列；用 AddressIO.schedule_run/schedule_safe 接到实际 early-address 候选。保留所有 signed metadata、任意 counts 及原输出 frame。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs`；无 GPU 加速计时。
