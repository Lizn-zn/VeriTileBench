# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ContextAttnFwd.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动 grid `g` 的全部 program（旧定理的任意 job 列表由完整 grid 代替）；IO 为公开 Algorithm IO（六个输入区域按 `extent` 整段读取，输出地址依赖元数据值），经 `ofAlgorithmAt` 转换，Q/K/V 按 FP32、元数据按有符号整数存储；admissible 为旧定理的 0 < BN。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意浮点代数、dot 支持、scale 与任意 job 列表，在 0 < BN 下证明 native 数组 IO 上的执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
