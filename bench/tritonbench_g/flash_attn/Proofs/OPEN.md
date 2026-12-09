# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FlashAttnScalarABIChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program（清空寄存器并设置 num_programs），并传入运行时 sm_scale；IO 为 Q、K、V 与输出 O、L；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空规则集下对任意布局证明两份完整 grid 程序等价（含全部原始标量 ABI）。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
