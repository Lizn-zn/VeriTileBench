# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ChunkCumsumKernel.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：pid 为自由参数，两侧只启动该 pid 的一个 program（与旧 IO 一致）；IO 为该 program 的 FP32 输入行与输出行；旧定理的有限进位域是 ADD-COMMUTE 规则的适用条件，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在带守卫域模型的代数下、空经验规则集中证明两份单 program 源码在有限进位域上等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
