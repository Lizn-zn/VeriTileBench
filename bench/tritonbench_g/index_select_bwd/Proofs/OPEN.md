# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.IndexSelectBwd.RoundedFP

- **结论：证明等价。** `RoundedFP.equivalence` 直接证明现有公开题面；`legal_inputs` 给出非空的一列、单位步长、整张规则表的标准输入见证。
- **证明路线：** 复用 Legacy 的逐 lane 写回、tail block 覆盖和 frame 方法，重新重放 actual rounded backend（保留 fp32Load、显式 cast 与 add，而非旧 Source.backend 的 identity load/cast）。两个宽度在所有活动 lane 上得到完全相同的 typed cell；证明完整内存相等、两侧访问安全、成功执行、外部 frame。通过 `RoundedKernelPair.of_one_program` 保留真实 launch 数据。公开前提（单位步长、单块覆盖、count ≤ 512）不变。
- **限制与数值依赖：** 只比较该单独 program，不声称任意重复行的完整 host 循环、IEEE 位值或 GPU 加速。无需新增舍入规则；未提供 GPU 加速计时。
- **公理：** `#axiomsClean equivalence` 和 `#axiomsClean legal_inputs`（标准公理集）。

- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧启动同一个单 program；IO 与 RealCorrect 相同；admissible 保留旧定理的单位步长、单块与小规模条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数与加法证明两份源码等价。
