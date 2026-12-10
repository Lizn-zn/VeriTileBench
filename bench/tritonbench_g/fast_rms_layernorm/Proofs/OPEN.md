# 结论：证明等价

公开 `equivalence` 位于 [Proofs/FPEquiv.lean](FPEquiv.lean)，直接证明不变的 [公开入口](../FPEquiv.lean) `original h backward eps ≡[R] candidate h backward eps`（保留现有 epsilon runtime 参数及 native 域）。Legacy 旧证明原样保留。

- `RoundedForwardRun`、`RoundedInputRun`、`RoundedWeightRun` 连接实际 rounded interpreter 和 Legacy 默认精度后端，核对两种 Gemma 分支、所有源操作及实际动态 weight-gradient 行循环；不另加舍入规则，不消除 cast。任意 Rounding / Plans。
- `RoundedRowSafety`、`RoundedWeightSafety` 在实际后端证明所有源访问安全，从现有 IO 容量推出所有范围。
- `RoundedPhases` 复用 `RuntimeForward.Grid`、`FPGridWeight`、`FPGridBackward`、`GridRun.complete`，对每个阶段的任意完整 CTA 顺序证明最终内存 readback 和精确 frame。实际 job 保留 runtime eps、clearRegisters 和 numPids。
- `RoundedGridCompare` 对原/candidate 复用 Legacy `SourcePair.source_exec/source_safe`，仅交换整数下标乘法；`RoundedGrid:complete` 分别处理 forward、空 backward 和 weight 梯度 grid 后再执行 input 梯度 grid。两侧可各自独立选择所有 CTA 的合法排序，仍得到整个最终内存（含 exact tagged cells）一致及公共 IO frame。
- `RoundedWitness:legal_inputs` 提供双方向的非空合法全表/标准输入见证。公开定理及关键引理均有 `#axiomsClean`。

**范围：** 完整公开前向/反向 host 调度、已有 gemma/普通分支、零行空后向规则及 runtime epsilon，不增加前提。未提供 GPU 加速计时，不宣称 GPU 实测或速度优势。
