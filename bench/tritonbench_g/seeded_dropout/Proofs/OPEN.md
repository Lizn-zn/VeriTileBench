# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SeededDropout.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。按 program：pid 为自由参数，两侧只启动该 pid 的一个 program（与旧 IO 一致）；IO 为该 program 的 1024 通道掩码输入与输出 tile；admissible 保留旧定理的 n<2^31、pid 在 grid 内与 seed ABI 条件。旧定理关于代数比较端口的条件属于代数，不进入 admissible。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在任意带 FP32 比较端口的代数与空规则集下证明两份单 program 源码等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
