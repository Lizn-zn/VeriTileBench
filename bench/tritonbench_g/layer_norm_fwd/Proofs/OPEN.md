# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LayerNormFwdNonzeroTile.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 M 个行 program（沿用旧 native IO 的 program id 与 numPids）；IO 为旧 native IO 的九个输入与七个输出窗口及其掩码；admissible 为旧定理的宽度检查、读写分离与 native 几何条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意浮点代数与比较实现，在宽度、读写分离与几何条件下证明完整普通 grid 的执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
