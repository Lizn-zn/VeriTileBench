# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.FlashDecode2PhiBlockChecked.RoundedFP

- **结论：等价。** `specification equivalence` 直接证明原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧在完整 batch × head grid 上以任意顺序启动所有 program；IO 为分片 LSE、分片部分输出与有符号长度，以及合并后的输出；admissible 保留旧定理的 D≤BD 与输入域条件（旧定理的顺序参数由任意顺序启动吸收）。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在原生 FP 项代数下证明两份完整 grid 程序等价。
- **证明路线：** 从实际 batch×head launch 恢复 row 标识，分别使用 `Raw.complete` 和 `PhiIO.safe`，再由 `SourcePair.source_exec/source_safe` 与通用 `schedule_congruence` 连接实际候选；保留独立 backing capacity、零长度/零除数、head 宽度 mask 及任意执行顺序。

- **验证范围：** `#axiomsClean equivalence` 与 `legal_inputs` 为标准公理子集；无新规则或公开假设。没有 GPU 加速计时。
