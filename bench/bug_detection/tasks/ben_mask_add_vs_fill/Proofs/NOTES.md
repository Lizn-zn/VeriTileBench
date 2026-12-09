# ben_mask_add_vs_fill — proved equivalent (2026-12-05)

## Classification: proved (rule 2), under the MMA-ADD-ZERO table row

`Proofs/FPEquiv.lean`, `equivalence (R : Rules) : equivalenceProblem R`, via
`Proofs/FP/CondEquivalent.lean`, `CondEquivalent.equivalent : pair.Equivalent`.
Axioms: propext, Quot.sound, Classical.choice.

The proof uses the third component of `AdmitsTable`, `MmaAddZero r`
(`bench/support/FP/Rounded/Core.lean`):

- a tensor-core step fixes every value it returns:
  `round mma x = fin y → round mma y = fin y`;
- a tensor-core step keeps zero exact: `round mma 0 = fin 0`.

The table row is `MMA-ADD-ZERO` in `bench/bug_detection/RoundedKernelPair.lean`,
backed by the GPU receipt in `bench/bug_detection/evidence/mma_add_zero/`.

## The kernels differ in one statement

Index 7 of the 16 lowered loop statements:

- original: `s = s + tl.where(blocked, -inf, 0.0)`
- candidate: `s = tl.where(blocked, -inf, s)`

**Per lane:**

- `0.0` is the literal `round none 0 = fin 0` (by `odd` and `finite`).
- Masked lanes: `fin s + negInf = negInf`, the same as the candidate's fill.
- Unmasked lanes: `round(s + 0) = s`. Every dot entry is either `0` or a value
  some tensor-core step returned (`CondBound.Fixed`), so the idempotence half
  of MMA-ADD-ZERO fixes it.
- Every dot entry is also bounded (|v| ≤ 2^39, `CondBound.entry_bound`), so no
  entry overflows.

## History

Before the row existed the task was kept OPEN (rule 1). Nothing in the table
made a tensor-core step exact on its own outputs, so a plan with about 5.6e8
zero-padding leaves could inflate a bounded entry past 2^127. The original then
computes `+inf + (-inf) = NaN` on a masked lane, while the candidate fills
`-inf`. That loophole is a property of the MMA unit, not a numerical
condition, so it was closed in the shared table, not per task. The earlier
conditional theorem (`EquivalentFor (AdmitsTable ∧ MmaExact)`) became this
unconditional one.

## Numerical check (2026-12-05, RTX 4090, Triton 3.8.0, torch 2.14.1+cu132)

Both kernels were written as Triton kernels statement by statement from
`Kernels.lean`. Inputs came from 4 distributions (N(0,1), 30·N(0,1),
uniform ±2^15, 90% `-0.0`), with 200 launches each at `num_warps` = 4 and 8.

**0 of 6,553,600** output bits differed in every configuration, and no NaN
appeared.
