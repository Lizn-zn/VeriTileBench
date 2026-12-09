# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SwigluBackward.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整二维 grid 上以任意顺序启动所有 program；IO 为 X、Y、DOUT 输入与 DX、DY、（重计算时）OUT 输出；admissible 保留旧定理的 B>0 与输出归属条件（旧定理的 tile 顺序由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在观察到的原生 FP32 模型下证明两份完整 grid 程序等价。
- **证明路线：** of_strict_launches 对实际完整二维 launch grid，使用 serialization_mapped 恢复任意独立 tile 排列；IOProof.implements/ GridEquivalence.candidate_implements 都连接同一初始 X/Y/DOUT、原 Ownership、可选 recompute 以及完整 DX/DY/OUT 观察与 frame。

- **验证范围：** `#axiomsClean equivalence` 及合法输入见证均通过标准公理审计；未新增规则和公开假设。没有 GPU 加速计时。
