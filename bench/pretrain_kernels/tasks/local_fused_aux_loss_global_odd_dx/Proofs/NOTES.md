# local_fused_aux_loss_global_odd_dx — open under the full public rounding table

## Numerical condition

The source has 513 rows × 128 columns (output 65664 lanes), with literal coefficient `0.000000012666132155889689`. The original materializes the first FP32 product `input1 * coefficient` into `vmul_2`, reloads it, multiplies the column value from `input0`, and broadcasts `vmul_3`. The candidate performs the same ordered two multiplications in one stage before the scratch/output write.

The sufficient condition currently used is **FP32 storage transparency**: `fp32Load x = x` and `cast p .real .real x = x` for the reached values. In the checked conditional proof we use the stronger, globally transparent backend `FP.Software.fp32Storage`. Under the rounded model these loads/casts invoke distinct rounding slots; `Rounding.exactOn` only fixes values on the corresponding grid. The standard input bound and `AdmitsTable` do not by themselves supply a connection between the computation slot's result and the subsequent storage/load grid. No arithmetic reassociation or new rule is assumed.

## Conditional theorem

[`Proofs/FP/Conditional.lean`](FP/Conditional.lean):

- `Conditional.conditional_agree` imports the existing `FP.AuxLossBackward.equivalent` and checks the original source, the candidate source and the whole public IO by definitional equality.
- `Conditional.rounded_agree` proves `(original.pair candidate).EquivalentFor (fun r => AdmitsTable r ∧ StorageTransparent r)` on the original standard input domain, not a modified `equivalenceProblem`. The extra condition says that replacing the rounded backend's FP32 storage operations by identities has no effect on that backend.
- The condition is sufficient, not claimed necessary. The proof neither asserts equality in all admissible roundings nor changes the rule table.

## Why no unconditional refutation

The removed store/reload could change the intermediate word if the storage condition fails. However, this alone does not establish an observable output difference in a whole-table rounding with a legal `StandardInputs` witness. Such a separating execution has not been derived here. No GPU measurement is used. The task stays open; no `equivalence` or `inequivalence` is registered.
