# ben_silu_x_sigmoid — proved equivalent (2026-12-05)

## Classification: proved (rule 2)

`Proofs/FPEquiv.lean`, `equivalence (R : Rules) : equivalenceProblem R`, via
`Proofs/FP/Rounded.lean`, `Rounded.equivalent : pair.Equivalent`.
Axioms: propext, Quot.sound, Classical.choice. No rounding law is used: the two
kernels store the same memory under every primitive model
(`Expansion.same_memory_any`).

## Both kernels rewritten to compile in Triton (2026-12-05)

Triton has no `silu`, and `tl.sigmoid` (via `exp`) accepts only fp32/fp64, so
neither kernel as first written compiled. Both now widen explicitly:

- original: `xf = x.to(tl.float32); y = xf * tl.sigmoid(xf)`
- candidate: `xf = x.to(tl.float32); sigmoid = tl.sigmoid(xf); y = xf * sigmoid`

These are the forms run on the GPU below. They lower to the same tagged
operations (cast, sigmoid and product all `fp32`); the only difference is the
extra `sigmoid` register, which is never stored.

## History

Before the rewrite the task was kept OPEN (rule 1): the DSL's `silu(x)`
lowered with an untagged final product, and the candidate's ops were tagged
differently, so equivalence needed `TagFree r := ∀ k d x, r.round k none d x =
r.round k (some .fp32) d x`. That conditional theorem
(`Proofs/FP/Conditional.lean`) is superseded by the unconditional proof and was
removed. The task-local `Proofs/FP/Expansion.lean` holds both new sources; the
shared `bench/support/FP/SiluExpansion.lean` still describes the old pair and
is used by other tasks, so it is unchanged.

## Numerical check (2026-12-05, RTX 4090, Triton 3.8.0, torch 2.14.1+cu132)

The check covers all 36,354 finite bf16 inputs with |x| ≤ 2^15, exhaustively.

- The candidate as first written (`tl.sigmoid(x)` on a bf16 `x`) does not compile in Triton: it fails
  with "Expected dtype ['fp32', 'fp64'] but got bf16" (from `exp`). Both kernels were rewritten as above.
- With both kernels computing in fp32 (the original as `x * tl.sigmoid(x)` on the upcast `x`, the
  candidate as separate `sigmoid` and product statements): **0 differing outputs**.
- Both differ from the float64 reference on the same 17 inputs.
- If the candidate rounds `sigmoid` and the product to bf16 instead (which violates `TagFree`): 917 outputs
  differ, each by 1 bf16 step. This is the kind of difference the condition excludes.
