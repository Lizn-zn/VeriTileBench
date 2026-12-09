# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：`p` 为自由参数，两侧只启动该 program（沿用旧 native IO 的 program id）；IO 为旧 native IO 的输入/输出窗口（按调用 dtype）；admissible 为旧定理的输出布局条件与配置属于 `configurations`。旧定理的有限进位数值域属于规则，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意浮点代数、dot 后端与带模型的有限域，在输出布局与配置条件下证明单 program 的执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
