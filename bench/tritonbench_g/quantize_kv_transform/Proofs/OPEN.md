# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.QuantizeKvTransform.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧对每个 token 启动一个 program，以任意顺序（旧的 token 置换由 launch 语义吸收）；IO 为输入行与目标元数据，以及散射到目标位置的 int8 编码与 FP32 scale；admissible 保留旧定理的 width>0、heads≤height、columns≤width 条件与目标非负互异的输入域。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 算术模型与空规则集下，对任意完整 token 置换证明两份程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
