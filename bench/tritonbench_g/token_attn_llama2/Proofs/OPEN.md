# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TokenAttnLlama2GridAxesChecked.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program；IO 为 Q、K、有符号长度/起点/位置与按长度掩码的分数行；admissible 保留旧定理的调用合法性与元数据值条件（旧定理的工作顺序由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生归约树代数下证明两份完整 grid 程序等价。
- **证明路线：** 重用 IOImplements.observed 的实际 backend/grid 结果及 ReuseEquivalence 的执行/安全迁移，任意独立 batch×head×block 排列。保留所有原 stride、metadata、active mask、Valid 与原有 host scale。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs`；无 GPU 加速计时。
