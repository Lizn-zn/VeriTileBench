# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program；IO 按现有 Real 窗口把六个输入端口与三个输出端口在整个 grid 上展平。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 表达式模型上、空规则集下证明两份完整 grid 源码等价（ArrayProgramIO）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
