# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.LayerNormOps.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 的 equivalenceForward / equivalenceBackward 直接证明全部原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。正反向两对各自启动同一个 program `pid`；IO 与 RealCorrect 相同；admissible 保留旧定理的正向/反向可接受条件。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数证明两对单 program 源码等价。
- **证明路线：** of_one_program 分别连接任意 pid 的实际正向和反向程序。由 exact-cell binding 得出旧 decoded binding，将原 admissible 保持为 dom.1，复用 Interface 两侧的 implements 与 PairEquivalence 的公式连接；保留 optional 分支，分别给出合法输入见证。

- **验证范围：** 所有公开结论及各合法输入见证均有 `#axiomsClean` 审计；没有新增规则或假设，也没有 GPU 加速计时。
