# ben_kv_cache_decode — refuted (re-done 2026-12-05)

## Classification: refuted (rule 3)

`Proofs/FPEquiv.lean`, `inequivalence`, via `Proofs/FP/Rounded.lean`
(row-1 readback in `Proofs/FP/RowOne.lean`).
Axioms: propext, Quot.sound, Classical.choice.

## Re-done under the MMA-ADD-ZERO row

The table gained a third rule, `MmaAddZero` (a tensor-core step fixes the
values it returns and keeps `0` exact). The old witness used row 0 and relied
on the 31 masked keys each inflating the accumulator. That breaks the new
rule, and under it row 0 cannot separate the kernels: after the one live key,
every further step adds `0` to a value the unit already returned. The new
witness uses row 1, where the two kernels accumulate two live keys in
different plans:

- Rounding `oneMma`: exact, except that an fp32 tensor-core step whose exact
  result is `1` returns `1 + 2^-23`. It admits the whole table.
- Plans: sequential chain for every dot length except `2`, which adds the two
  rounded products along a tree. The model lets hardware pick the plan per
  length.
- Inputs: `q = k = 0`, and `v = 2` at offsets 0 and 128 (keys 0 and 1 of head
  0, column 0), `0` elsewhere. Row 1 then has probabilities `1/2, 1/2` in both
  kernels, so both products are `1`.
- Original (`p · v` over 32 keys, chain): `0 + 1 ↦ 1 + 2^-23`, `+1 ↦ 2 + 2^-23`,
  and the 30 masked zeros leave it unchanged.
- Candidate (row 1 over 2 keys, tree): each product `1 ↦ 1 + 2^-23`, and their
  sum is `2 + 2·2^-23`.
- The bf16 store is exact in this backend, so output offset 2048 differs.

The difference comes from the accumulation length, which the two kernels
really do differ in, not from rounding the masked zeros.
