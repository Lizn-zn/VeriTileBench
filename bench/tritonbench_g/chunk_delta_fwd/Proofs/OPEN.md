# 结论：证明等价

公开 `equivalence` 位于 [Proofs/FPEquiv.lean](FPEquiv.lean)，直接证明不变的 [公开入口](../FPEquiv.lean) `original p ≡[R] candidate p`。完整 grid、key/weight/value 与可选初始状态、history/corrected 与可选最终状态、原 ShapeValid 条件和实际 CTA ABI 均保持。旧 `LegacyFPEquiv.lean:chunk_delta_addressFold_equiv` 原样保留。

- `RoundedBodySteps.lean`、`RoundedBodySafety.lean` 针对实际 inner loop 的十条语句连接任意舍入和任意共享 Plans 的后端与 Legacy generic `DotPrimitive`，两次 `allow_tf32=False` dot 均使用实际 `dotValues` 的 IEEE 路线，未替换为 tensor-core FMA 或改写精度。
- `RoundedEdges.lean`、`RoundedEdgeSafety.lean` 连接完整外层、内层的前后缀（seed/final flags、history 读写）；`RoundedConnection.lean` 复用通用 statement/list 及 counted-loop congruence，证明完整实际源的执行与 trace safety，而非仅观察末值。
- `RoundedGrid.lean:complete` 复用 `PairSource.complete`（仅整数地址乘积折叠）、`GridSchedule.executes`、`IOSafety.schedule`、`grid_spec`、`IOBinding.outside`，证明两侧独立任取合法完整序列化时安全、执行成功、全部三个输出通道（含原 flags/masks）tagged cells 一致且外部 frame 不变。
- `RoundedWitness.lean:legal_inputs` 提供全一维密集形状及 seed/final 皆开启的非空 grid，合法零值输入和全规则表舍入 `nearestExactSingle` 的 StandardInputs/InputCells/InBounds 证书。公开定理和关键引理均有 `#axiomsClean`。

**范围：** 原选定 FP32 源码和 integer-address-fold candidate，完整 grid 与现有 shape 合同。未提供 GPU 加速计时，不宣称 GPU 实测或速度优势。
