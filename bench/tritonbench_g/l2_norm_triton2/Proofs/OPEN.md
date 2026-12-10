# 已证明：公开 RoundedKernelPair 题目

## VeriTile.Bench.Repairs.L2NormTriton2.RoundedFP

- **结论：等价。** `Proofs/FPEquiv.lean` 的 equivalenceForward / equivalenceBackward 直接证明全部原公开题面。
- **新规格：** [FPEquiv.lean](../FPEquiv.lean)。正反向两对各自在完整行 grid 上以任意顺序启动所有 program，并传入运行时 eps；IO 与 RealCorrect 相同；admissible 无额外条件，与旧定理一致。
- **旧规格：** [LegacyFPEquiv.lean](LegacyFPEquiv.lean)，原文完整保留。旧定理对任意代数证明两对完整行 grid 程序等价。
- **证明路线：** 正向复用 l2_norm_triton1 的完整行 grid 等价（两个公开程序定义相同）。反向用 of_strict_launches 分别提取独立任意 row serialization，逐行归纳保持 X 和 DY、完整 DX 写回和 frame；B<N 的未写输出保留初始 cell。eps runtime binding 和原 scope 不变，两侧各有安全证明及合法输入见证。

- **验证范围：** 所有公开结论及各合法输入见证均有 `#axiomsClean` 审计；没有新增规则或假设，也没有 GPU 加速计时。
