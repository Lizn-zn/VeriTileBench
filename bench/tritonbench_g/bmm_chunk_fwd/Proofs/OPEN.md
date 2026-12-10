# 结论：证明等价

公开 `equivalence` 位于 [Proofs/FPEquiv.lean](FPEquiv.lean)，证明不变的 [公开入口](../FPEquiv.lean) `original p c ≡[R] candidate p c`。原 Legacy 保留。沿用完整主 grid、可选 causal 上三角清理 grid、输出为空时不启动及全部现有 IO 条件；未新增配置或数值假设。

- `RoundedBodyReference` / `RoundedReference` 将旧 NativeGraph 的固定 seeded MMA 实现换为**实际源级二参数 dot 后单独 add**，保留原 K block 顺序及任意 rounding/dot plans。循环中显式 tagged cast 与循环外 output untagged cast 分开适配；不假定两 slot 相等，不用固定 K8 或另一份 source。
- `RoundedPrefixSteps`、`RoundedSetupSteps`、`RoundedBodySteps`、`RoundedTailSteps` 和 `RoundedConnection` 逐段连接实际源与该独立 recurrence；`RoundedSafetyParts` / `RoundedSafety` 核对真实执行中的全部 active 输入/序列 ID/输出访问。
- `RoundedIO:disjoint_of_cells` 从不变的公开 exact-cell tags（A/B=.real、Seq=.int、initial Out=.fp32）推出 active input cell 不会与任何合法 Out 写地址重叠。不假定 region 名不相同；保留所有原有可接受别名。由所证地址界、Legacy geometry 及 `RoundedReadStable`、`RoundedMainGrid` 通过共享 `schedule_writes` 证明完整主 grid 独立序列化。
- `RoundedCleanup` 连接实际 +0 upper-triangle cleanup 的执行和 trace safety，`RoundedCleanupGrid` 复用 `CleanupSource.successful_schedule` 的任意排列和 exact write cells。`RoundedGrid:complete` 保证两侧独立完整调度安全、成功、整个最终内存相同及原 IO 外部 frame。
- `RoundedWitness:legal_inputs` 给出整表 rounding、非空 causal source grid、实际已绑定的标准域输入见证。公开定理及辅助引理均接受 `#axiomsClean`。

**范围：** 现有 FP32 specialization、真实 index-commuted candidate、所有公开授权的配置和完整主/清理调度。未提供 GPU 加速计时，不宣称 GPU 实测或速度优势。
