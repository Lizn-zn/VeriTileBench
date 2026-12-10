# 结论：证明等价

公开 `equivalence` 位于 [Proofs/FPEquiv.lean](FPEquiv.lean)，直接证明 [原公开题面](../FPEquiv.lean) 的 `original c scale ≡[R] candidate c scale`，保留完整 3D grid、源码的显式 FP32 `scale`、正 BT 契约、全部掩码和 K 循环。未更改 public IO、kernels、Legacy 或 RealCorrect。旧 `whole_kernel_equiv` 的符号图和观察保持原样。

- `RoundedBackend.lean` 重放真实 typed 源码三段，对每个实际舍入和 plans 证明执行和安全与 Legacy generic `FPValue` adapter 一致。末尾的 FP32 store conversion 原来使用无 tag 的 precision slot；在 adapter 中显式接上该真实 slot，未把它当成 `.fp32` slot 或假设它们相等。
- `RoundedConnection.lean` 的 `dots` 实例化所有三个真实 `allow_tf32=False` dot 为 rounded dotValues，含任意合法树和链；`source_congr` 经共享 `rangeInt_backend_congruence` 和 `append_backend_congruence` 迁移完整源码。
- `RoundedGrid.lean` 复用 `FPGrid.complete`、`FPGrid.returned`、`IONativeSafety.source_safe` 和 `PairSource.execution_eq/safe_iff`；两侧各自任取允许的完整 permutation。所有 active 输出 exact tagged cells 一致、全体执行安全成功、外部 frame 保留。不是固定列举顺序、单个 CTA 或实数数学公式的等价。
- `RoundedWitness.lean` 的 `legal_inputs` 提供 B=H=T=K=V=BT=1 的合法非空 grid、输入 bound 和 `nearestExactSingle_admitsTable` 全规则表见证。各公开/关键定理经过 `#axiomsClean`，仅标准 Lean 公理。

**现有范围限制：** 公开输入来自原 native IO 的五个平铺 FP32 存储视图（Lean `.real`）和完整 FP32 输出。仅比较当前 CSE candidate 的重用行 lane vector；不主张其他 storage branch 或改写的结论。候选未提供 GPU 加速计时，等价证明不代表 GPU 实测或速度优势。
