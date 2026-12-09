# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.RmsnormFused.RoundedFP

- **结论：证明。** `specification equivalence`，直接证明原公开题面；不增加 `Shape.Valid` 条件。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。两侧对每一行启动一个 program，以任意顺序（清空寄存器并设置 num_programs），并传入运行时 eps；IO 为 X 行与权重、以及 Y 行；旧定理无条件，故 admissible 为 True。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理在空规则集下对任意区域与尺寸证明两份单 program 源码等价。
- **证明路线：** [RoundedLoops.lean](RoundedLoops.lean) 复用旧 `Runtime` 的实际精度化 load、accumulator 与写回定义，验证原始两次 range 的每个迭代、actual TraceSafe、准确读写、外部 frame 和运行时 eps。proof-only 指令分解逐项连接原源码（definitional equality），不替换 kernel。归一化值严格沿原来的 load、where、逐次乘加、sum、sqrt 和除法回调计算。对任意正 stride B，输出循环证明每个有效 k 的读回，并覆盖 B=0 时实际不写回的分支。
- **范围：** 完整 row grid，任意 N、B（含多 tile、N=0、B=0）、运行时 eps、两侧独立序列化，不附加旧单 tile 的 width≤block、正宽度或 Shape.Valid 中其他界。使用 `schedule_writes` 的共同只读不变式和行 writer 唯一性、`of_strict_launches`。保留旧 [ConditionalEquivalence.lean](ConditionalEquivalence.lean) 的 `conditional_equivalence` 作为旧单 tile 辅助结论；新公开证明不依赖该前提。无新增数值规则；`legal_inputs` 提供整表准入、标准界内的非空输入。所有公开结论和见证通过 `#axiomsClean`。未提供 GPU 加速计时。
