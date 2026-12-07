# Bug-detection equivalence problems

65 independent Lean problems: 30 negative controls, 20 algebraic rewrites and
15 parameter variants. [Browse the problems](TASKS.md).

The [collection audit](../../documents/bench/IMPORTED_KERNEL_AUDIT.md) records confirmed conversion
defects and remaining proof obligations separately from compilation.

Each problem keeps its own complete source and interface:

- `Kernels.lean`: readable `triton { ... }` original/candidate lowerings with
  explicit storage types, casts, masks, arithmetic order and full output scope.
- `IO.lean`: the complete memory layout, scratch footprint, launch, named
  mathematical arrays and input/output coordinate equivalences. The FP view
  derives its addresses and sizes from that layout and retains storage types.
- `Contract.lean`: independent Real formulas and the allowed input domain.
- `Correct.lean`: the `Spec.Real (IO ⊨ fun ... => ...)` problem, including full
  execution, safety, output and exterior-frame obligations. Label-dependent
  losses use the restricted-input version of the same judgment.
- `FPEquiv.lean` defines `original ≡[R] candidate` for the admitted
  FP32 scalar rules, the task's shared runtime and its typed IO contract.
- `Proofs/Backend.lean`: unsolved connections to supplied native source schedules.
- `Misc/Validation.lean`: interface and coordinate checks.

The 65 fixed Lean pairs have public FP goals. The inventory links each
pair to its proof, refutation or open goal and reports independent comparator
replay separately. [Lean FP pair inventory](../../validation/lean-fp-pairs/README.md)

The native backend bindings in `Proofs/Backend.lean` and the Real goals in
`Correct.lean` have separate proof obligations. The collection audit and
`task.json` describe the imported interfaces.

The complete shape is fixed per problem in `task.json`. Probe scales are metadata,
not extra input restrictions. Finite attention sentinels remain finite in the
Real formula; they are not replaced by zero masked probability. MoE keeps top-k
selection, tie policy, selected-token GEMM sizes, capacity order and probability
placement. A native tie policy must be connected explicitly or its input domain
restricted. Native primitive approximations and backend lowering remain proof
obligations.

To check the result inventory, run the following command from the repository root.

```bash
python3 scripts/bench/check_lean_fp_pairs.py
```

The pair inventory includes commands to build a public theorem and replay its
auxiliary proofs. The import-time compilation record belongs to the exact
source snapshot named in the collection audit.
