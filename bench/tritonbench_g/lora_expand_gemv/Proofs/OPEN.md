# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 输出列 × batch grid 上以任意顺序启动所有 program；IO 为适配器索引、激活、FP16 权重与旧输出，以及输出；admissible 保留旧定理的几何与索引条件（索引表 raw 存在且所选条目等于输入索引）。旧 IO 的符号标签输入域属于旧模型，不进入新题。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意代数与归约计划、符号标签输入与任意合法顺序下证明两份完整 grid 程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
