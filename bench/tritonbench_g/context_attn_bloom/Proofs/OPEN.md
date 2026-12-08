# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.ContextAttnBloomWhole001.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。完整 grid：保留旧调度对元数据的依赖——有批次存在新 token 时，两侧在一次 launch 中启动全部 program，否则不启动；IO 为公开 Algorithm IO（八个输入区域按 `extent` 整段读取，输出地址依赖元数据值），经 `ofAlgorithmAt` 转换，Q/K/V 按 FP32、元数据按有符号整数存储；admissible 为旧 native 域的 Real 版本（空 grid，或原元数据与布局条件）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意 WordISA，在 native 域（空 grid 或元数据条件）上证明两份完整元数据选择调度的 native 执行等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
