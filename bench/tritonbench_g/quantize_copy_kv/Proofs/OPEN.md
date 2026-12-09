# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.QuantizeCopyKv.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧对每个 token 启动一个 program，以任意顺序；IO 为目标元数据与输入行、以及按目标位置写入的 int8 编码与 FP16 scale；admissible 保留旧定理的宽度为正、heads≤height、目标互异条件，以及元数据等于 dest 的输入域。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 算术模型与空规则集下，于同一元数据/输入域上证明两份完整调度等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
