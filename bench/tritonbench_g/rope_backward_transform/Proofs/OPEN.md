# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RopeBackwardTransform.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：一次 launch 启动旧行调度里的全部行 program（旧 IO 按逆序串行执行同一列表；新语义下同一 launch 内顺序任意）；IO 为旧 IO 的四个输入，Q/K 原地更新，输出窗口取旧 IO 的结果读取窗口（含未改动的奇数尾部）；旧定理无输入条件，admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意 FP.Config 的 native FP32 后端与全部 Tagged 载荷（含非有限字）证明完整 grid 的结果读取等价，不需要数值改写规则。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
