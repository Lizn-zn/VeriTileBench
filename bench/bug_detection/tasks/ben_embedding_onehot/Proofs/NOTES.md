# ben_embedding_onehot — refuted (re-done 2026-12-05)

## Classification: refuted (rule 3)

`Proofs/FPEquiv.lean`, `inequivalence`, via `Proofs/FP/Rounded.lean`.
Axioms: propext, Quot.sound, Classical.choice.

## Re-done under the MMA-ADD-ZERO row

The table gained a third rule, `MmaAddZero` (a tensor-core step fixes the
values it returns and keeps `0` exact). The old witness inflated every fp32
tensor-core step by `1 + 2^-23`, which breaks that rule, so the refutation was
rebuilt with a witness that satisfies it:

- `oneMma`: exact, except that an fp32 tensor-core step whose exact result is
  `1` returns `1 + 2^-23`. It admits the whole table (`oneMma_admitsTable`).
- Inputs: every weight is `1`.
- The original stores the weight row directly (`1`).
- The candidate computes it as a one-hot matmul. Its fusedChain accumulator
  passes through `1`, which rounds to `1 + 2^-23`. After that the accumulator
  is never `1` again (`Reach`, `reach_ne_one`), so the stored value is not `1`.
