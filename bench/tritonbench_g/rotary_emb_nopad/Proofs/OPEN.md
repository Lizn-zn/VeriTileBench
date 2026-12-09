# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RotaryEmbNopad.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：cached 选择无缓存或带缓存版本，(pid0, pid1) 为自由参数，两侧只启动该 program（与旧 IO 一致）；IO 与 RotationIO 的 uMemory / cMemory 相同；admissible 保留旧定理的 heads>0（无缓存）或 token 在范围内且元数据非负（带缓存）条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件在原生节点代数与指令模型、空规则集下分别证明无缓存与带缓存两对单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
