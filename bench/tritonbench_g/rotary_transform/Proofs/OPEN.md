# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RotaryTransformTileChecked.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：两侧在一次 launch 中启动全部 program（沿用旧 native IO 的 program id 与 numPids；空形状不启动）；IO 为旧 native IO 的六个输入，输出窗口取旧 IO 的结果读取窗口（整行，含直通尾部），故两侧整行结果都被比较；admissible 为旧定理的配置有效性与元数据/直通尾部域。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意 native 指令集与 cu64/off64 选择，在有效配置与域条件下证明完整 grid 的结果读取等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
