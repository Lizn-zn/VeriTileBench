# 已证：公开 RoundedKernelPair 题目

- **结论：等价。** [Proofs/FPEquiv.lean](FPEquiv.lean) 的 `specification equivalence` 直接证明 [公开题面](../FPEquiv.lean) 的实际 original 与 candidate 对比。
- **证明路线：** 保留 [LegacyFPEquiv.lean](LegacyFPEquiv.lean)；将旧 Tile/Grid 执行、跨块读写稳定性和 frame 引理迁移到实际 rounded backend。特别保留了源码 FP32 load、指定精度运算及未标记的 0 比较 literal。候选只交换动量更新的加法操作数；从 Ext.add 的各个特殊值分支得到相同的舍入输入，逐语句连接真实计算。通过 `serialization_mapped` 与 `RoundedKernelPair.of_strict_launches_on` 对两侧独立允许的完整 grid 顺序证明安全、成功、P/M 输出和 frame；B=0 的空 grid 也包含在原范围之内。
- **原范围：** Lion/Adam named update，P 和 M 原地更新、G 只读；四个 runtime scalar 与现有 total/n/B 参数不变，无额外数值条件。
- **非空性与公理：** `legal_inputs` 给出满足公开 admissible、StandardInputs、InBounds、InputCells 且承认整表的舍入实例；公开结论与非空性均附 `#axiomsClean`。
- **证据范围：** 这是规则集下的形式化等价结论，不声称完整 IEEE FP32 位值一致实验；未提供 GPU 加速计时。
