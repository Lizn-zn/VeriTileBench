# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.F8ConversionUtils.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。单个 program（pid 任意，沿用旧公开 IO 的单程序窗口）：一次 launch 一个 program；IO 为该 program 的有效输入块与输出块，dtype 为 profile 的存储 dtype；旧定理无输入条件，admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对六种存储 profile 与任意区域/N/B 证明两个完整类型化 kernel 等价（GuardedFragment，空假设表），只交换整数下标乘法的操作数。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
