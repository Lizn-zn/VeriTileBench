# Pretraining kernel equivalence problems

The catalog contains **269 cases**: 261 LOCAL cases and 8 TE cases. Forward,
input-gradient, weight-gradient, routing, optimizer, and attention variants are
separate cases. Each task has its own directory under `tasks/`. Supporting
proofs may import lemmas from other tasks.

264 cases have a fixed Lean program pair and a public FP goal. Five
SiTU-GLU entries still have an open reference. The result table links each
fixed pair to its proof, refutation or open goal and tracks independent replay.
[Lean FP pair inventory](../../validation/lean-fp-pairs/README.md)

The [collection audit](../../documents/bench/IMPORTED_KERNEL_AUDIT.md) records confirmed conversion
defects and remaining proof obligations separately from compilation.

Each task exposes the following files.

- `Kernels.lean`: two explicit arithmetic programs in the Triton DSL.
- `IO.lean`: typed inputs, complete scratch/output layout, coordinate
  equivalences, and execution schedule.
- `Contract.lean`: the Real formula and allowed input domain.
- `Correct.lean`: the complete Real execution, safety, output, and frame goal.
- `FPEquiv.lean`: the conditional `original ≡[R] candidate` problem and its proof or refutation for a fixed pair.
- `Proofs/Backend.lean`: the outstanding connections to native implementations.
- `Misc/Validation.lean`: small interface checks.

Draft programs are explicit arithmetic lowerings. In particular, an attention
lowering is not yet a certified implementation of an external fused attention
kernel. Native tiling, reduction order, layout, launch configuration, and
rounding connections remain outstanding wherever the task records a pending
binding. Each task documents its admissible inputs and shares the primitive backend
between its two checked-in kernels.

Dynamic capacities and document boundaries are public input conditions.
Where a capacity depends on floating metadata, the FP goal takes an explicit
decoder and includes the decoded capacity condition. Its connection to the
selected numerical models remains pending. Tasks with a non-real literal also
expose a separate finite Real specialization and an unsolved connection goal.

To check the result inventory, run the following command from the repository root.

```sh
python3 scripts/bench/check_lean_fp_pairs.py
```

The pair inventory includes commands to build a public theorem and replay its
auxiliary proofs. The import-time compilation record belongs to the exact
source snapshot named in the collection audit.
