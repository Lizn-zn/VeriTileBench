# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。全局 argmax：先以任意顺序启动第一阶段全部 program（带主机标量 M/program_base），再启动第二阶段；按维 argmax：以任意顺序启动全部 program。IO 分别为输入行、已初始化索引窗口、两块 scratch 与选中索引，或输入张量与各行索引。admissible 保留旧定理的块大小、grid 覆盖、索引初始化与非空归约轴条件；旧定理里描述原生归约树的 `GlobalPrograms` 数据参数属于模型，不进入陈述。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP32 字代数与给定归约树下证明两对程序等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
