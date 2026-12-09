# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.KldivTriton.Kernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。前向与反向各自在完整行 grid（rows 个 program）上以任意顺序启动；IO 为按行跨步的输入与输出；admissible 保留旧定理的 B>0 与输出行地址单射条件（旧定理的 work 顺序参数由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意 tile 模型与任意合法行顺序下证明前向、反向两对程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
