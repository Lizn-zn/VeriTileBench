# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.AdamUpdateTriton.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 grid 上启动实际源码 kernel，每个 program 绑定四个运行时 FP32 标量；IO 为完整的 P、G、M 数组，P 与 M 原地更新。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在 FP32 原生字模型上、空规则集下证明两份完整 grid 源码逐字相等。
- **缺口：** 需把旧的原生字结构证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。候选只交换加法操作数，预期可由 ADD-COMMUTE 的严格形式得到。
