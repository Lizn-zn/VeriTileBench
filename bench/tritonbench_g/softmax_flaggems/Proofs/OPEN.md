# 保留：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2.RoundedFP

- **结论：保留。** 未声明 `fp_equivalence` 或 `fp_inequivalence`。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。backward 选择前向或反向（前向用 P 作输入区域 X）；两侧在完整 grid 上以任意顺序启动所有 program；IO 与 Interface.layout 相同；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧文件在空规则集下分别证明前向与反向（含 inner/noninner、单/多 tile 分支）的单 program 源码与其地址候选等价。
- **缺口：** 需把旧证明迁移到 rounded-real 模型：对每个承认规则表的舍入，证明两侧在每个可接受输入上安全执行、输出单元一致且外部 frame 不变。
