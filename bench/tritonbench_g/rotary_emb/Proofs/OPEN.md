# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RotaryEmb.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：pids 为自由参数，两侧只启动该 program 的一次调用（与旧 IO 一致）；IO 为该 program 读取的 Q/K 半部与 cos/sin 系数及四个输出半部；admissible 保留旧定理的 shape.Valid 条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生节点代数与指令模型、空规则集下证明两份完整单次调用等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
