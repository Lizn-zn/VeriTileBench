# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.MatmulLeakyrelu.KernelOnly.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上以任意顺序启动所有 program（并设置 num_programs）；IO 为 A、B 与输出 C；admissible 保留旧定理的 C≠A、C≠B 条件。旧定理关于 TF32/FP32 收缩的数值前提属于规则，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件对空 FP32 准入表给出反例（refutation），并在收缩规则的数值前提下给出条件等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
