# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：每个 segment 一次 launch，按 segment 顺序串行（segment 可在输出上重叠，旧调度同样按 batch 顺序），launch 内为该 segment 的全部 tile program（沿用旧 job 的 pid/numPids）；ABI 固定为旧定理要求的 FP32/FP16/FP32，三种元数据宽度与 ADD_INPUTS 保持任意；IO 为旧 IO 的六个输入，输出窗口取旧 IO 的结果读取窗口（全部输出格，含 segment 外的格）；admissible 为旧定理的元数据域与几何条件。旧 native 域中 FP16 权重字可往返的条件属于 Raw 字表示，在 rounded-real 输入下不再出现。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意 native 原语与余下代数，在 FP32/FP16/FP32 ABI、私有区域、segment 适配、维度一致、容量与连续布局条件下证明完整 grid 的结果读取等价，不使用浮点改写。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
