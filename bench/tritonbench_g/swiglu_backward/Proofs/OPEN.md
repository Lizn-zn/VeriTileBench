# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SwigluBackward.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整二维 grid 上以任意顺序启动所有 program；IO 为 X、Y、DOUT 输入与 DX、DY、（重计算时）OUT 输出；admissible 保留旧定理的 B>0 与输出归属条件（旧定理的 tile 顺序由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在观察到的原生 FP32 模型下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
