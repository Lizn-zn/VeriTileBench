# 结论：证明等价

公开 `equivalence` 位于 [Proofs/FPEquiv.lean](FPEquiv.lean)，直接证明不变的 [公开入口](../FPEquiv.lean) `original p ≡[R] candidate p`。保留完整 grid、两阶段因果注意力、Q/K/V/QS/KS 与 FP16 输出，以及输出 region 和所有 inputs 分离的原前提（仍允许 read-only aliases）。旧 `LegacyFPEquiv.lean:quotient_remainder_equiv` 原样保留。

- `RoundedBodySteps.lean` 和 `RoundedBodySafety.lean` 核对两个实际展开的循环各 22 条 body 语句，连接任意 Rounding/Plans 的真实后端与 Legacy generic Dot port；保留 TF32 QK、FP16 V/P/PV、FP32 carry、实际各精度 slot。未固定 K8/native schedule，也未合并 typed cast 或替换 dot/FMA。
- `RoundedPrefix*`、`RoundedMiddle*` 和 `RoundedTail*` 核对两个 loop 之间、之前和之后的全部语句及实际 trace safety；`RoundedConnection.lean` 使用通用 `list_backend_congruence_of_steps`、`dynamic_range_backend_congruence` 和 `append_backend_congruence` 连接完整 source。
- `RoundedGrid.lean:complete` 复用 `PairConnection.source_pair`（只改变整数 quotient/remainder）、`Kernel.grid_result`、`IOBinding.schedule_safe/run_eq` 与通用 serialization/schedule transport，得到两侧任取独立合法完整序列化时安全、成功、所有 FP16 output exact-tagged cells 一致以及外部 frame。
- `RoundedWitness.lean:legal_inputs` 证明 B=H=length=1、固定 128 宽度的非空 grid 与合法零值输入、完整规则表 `nearestExactSingle`、StandardInputs/InputCells/InBounds，公开定理和关键引理均有 `#axiomsClean`。

**范围：** 原选定两阶段因果源码、整数 head index candidate、完整 grid 和现有 region 分离条件。未提供 GPU 加速计时，不宣称 GPU 实测或速度优势。
