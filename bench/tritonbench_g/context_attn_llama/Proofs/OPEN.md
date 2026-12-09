# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ContextAttnLlama.KernelOnly.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 program（旧定理的任意 job 顺序由 launch 语义吸收）；IO 为公开 Algorithm IO（八个输入区域按 `capacity` 整段读取，输出按宿主元数据收集），经 `ofAlgorithmAt` 转换，Q/K/V 按 FP32、元数据按有符号整数存储；admissible 为旧定理的三项区域分离与 start/sequence/prompt 元数据一致条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意浮点代数、dot 支持与任意 job 顺序，在三项区域分离与元数据条件下证明 native 数组 IO 上的执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
