# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkedCumsumFwd.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 (batch, chunk, head) grid 上以任意顺序启动所有 program，并传入运行时 dt_min、dt_max；IO 为 dt、rate、可选 bias 输入与两个输出；admissible 保留旧定理的 Sizes（各尺寸 < 2^63）条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 模型与前缀计划下、空规则集中证明两份完整 grid 等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
