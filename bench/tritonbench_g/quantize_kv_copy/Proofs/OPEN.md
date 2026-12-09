# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.QuantizeKvCopy.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 (token, head) grid 上以任意顺序启动所有 program；IO 为 K 分组与目标元数据，以及按解码槽位写入的 int8 编码与 scale；admissible 保留旧定理的 groups≤block、目标互异条件，以及元数据等于 dest 的输入域。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生指令与归约树模型、空规则集下证明两份完整程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
