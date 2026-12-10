# 结论：证明等价

公开 `equivalence` 位于 [Proofs/FPEquiv.lean](FPEquiv.lean)，直接证明原 [公开入口](../FPEquiv.lean) `original p ≡[R] candidate p`。保留原 `∃ bases, Domain p bases` 和输出与所有输入 region 分离的条件、完整三维 grid、全部实际 TF32/FP32/FP16/BF16 精度、源码控制与尾部掩码。原 Legacy `grid_equiv` 原样不动。

- `RoundedBodySteps.lean` 和 `RoundedBodySafety.lean` 独立核对原版的实际 21 条 loop body，对每个公开 Rounding 和所有合法 Plans 使用实际 `dotValues` 和真实 cast/load/sum slot，特别不合并 FP16 内部与 BF16 存储格式。
- `RoundedEdges.lean` 完整前后缀执行和安全，`RoundedConnection.lean` 复用新增的通用 `list_backend_congruence_of_steps` 和 `dynamic_range_backend_congruence`（`bench/support/FP/Rounded/StatementCongruence.lean`）与已有 `append_backend_congruence` 来连接真实完整动态 loop 后端。通用 helper 只依赖已有 backend 语义，不 import 任一 task。
- `RoundedGrid.lean` 复用 `Pair.kernel_run/kernel_safe`（实际 arbitrary Algebra，只有 row-base signed multiply 变 shift）、`IOResults.implements` 及 `serialization_mapped`、`schedule_congruence`：两侧可以独立选取任意合法完整 permutation，得到安全、成功、实际 BF16 tagged output cells 一致及完整外部 frame。
- `RoundedWitness.lean:legal_inputs` 提供 B=H=length=1、密集 96-width 的公开合法非空 grid、真实全规则表舍入及 StandardInputs/InBounds/exact input cells。所有关键结果及公开定理 `#axiomsClean` 只含标准 Lean 公理。

**范围：** 当前公开的 selected kernel 与 row-index shift candidate，完整 grid 和原 host 形状/布局合同，未扩大或弱化公开题面。未提供 GPU 加速计时，证明不宣称 GPU 实测或速度优势。
