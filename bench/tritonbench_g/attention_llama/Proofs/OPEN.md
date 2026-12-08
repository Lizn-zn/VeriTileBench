# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动原二维 grid 的全部 CTA，`sm_scale` 作为运行时标量参数（旧定理的标量 ABI 转换由 Ext 标量代替）；IO 为旧 native 内存布局（FP16 Q、FP16 或有符号字节 E5M2 的 K/V、FP16 输出）；admissible 为旧定理的头维度、正尺寸、输出单射与 E5M2 有符号字节条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意目标运算、标量 ABI 转换与参数，在上述条件下证明完整 grid 的 native 执行等价（固定 native 选择模型）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
