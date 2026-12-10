# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TokenAttnMistralGridYChecked.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧以任意顺序启动 work 列表中的全部 program；IO 为每个 work 项的有符号元数据、token 表、概率与 value，以及输出行；admissible 保留旧定理的区域分离、写地址唯一与元数据条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生归约树代数下证明两份程序在同一 work 列表上等价。
- **证明路线：** 将真实 typed sum 完全实例化到 rounded backend，复用 Binding.facts、IOSafety、IOExecution、Grid.whole。对两侧独立任意排列分别执行而保持原给定 work list 对 counts/IO 的映射；通过 AffineEquivalence 连接候选，保留原输入域和 frame。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs`；没有 GPU 加速计时。
