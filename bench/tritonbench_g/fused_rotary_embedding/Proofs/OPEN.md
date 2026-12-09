# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整源 grid 上以任意顺序启动所有 program；IO 为 Q/K/V/cos/sin/上下文长度/块表输入与原地 Q、间接 K/V cache 输出；admissible 保留旧定理的配置合法性与元数据域条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 指令与任意其余代数下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
