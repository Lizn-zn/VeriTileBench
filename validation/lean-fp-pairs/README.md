# Checked-in Lean FP pairs

The two catalogs contain 329 fixed pairs. Nine have baseline results and 320 belong to this verification run. The five SiTU-GLU cases have an open reference and appear separately in the evidence inventory.

The collection manifests and `task.json` files describe the imported snapshot
at Bench commit `eec23a7b6407fe3b0ebead12ee5f84c57b1edd27`. Run the
collection-level `--verify-record` commands in a checkout of that commit.
They check its seven-file layout and reject additional Lean proof files.
In the proof checkout, run `python3 scripts/bench/check_lean_fp_pairs.py --scope requested`
to check the public statements and auxiliary modules. The `results.tsv` table
lists each verdict and its comparator status. Each task’s `Proofs/Backend.lean`
states the separate native binding obligations.

The public question for each fixed pair is `original ≡[R] candidate`.
`R : FP.ScalarArithmetic.Rules` refers to the exported two-gates FP32 scalar
table. Each accepted row specifies its guarded operands. The model reads each
FP32 word through the backend's typed literal operation, with distinct words
represented distinctly. A word satisfies a guard exactly when it does in
`FP.Guarded.strictDomain` (finite, nonzero finite, or positive finite).
[Guard definition and word correspondence](../../bench/bug_detection/ScalarRuleDomain.lean)

Each task binds the two kernels, the output storage signatures and its
shared runtime in `FPEquiv.lean`. The runtime specifies the primitive model,
input and scratch layout, and metadata admissibility. Dot, comparison and
small-integer cast requirements appear in the relevant execution profiles.
A proof using a rewrite must check its precision and operand guards.

A `specification fp_equivalence` establishes the relation. A
`refutation fp_inequivalence` establishes its negation. `OPEN` identifies a
stated goal awaiting either result. `PROVED` and `REFUTED` record Lean
theorems. The separate `comparator` column records independent replay of
the theorem and its proof dependencies. [Per-task results](results.tsv)

Strict execution proofs can establish equivalence without spending an
experimental rule. A numerical step requires an actual full-domain
interpretation and successful safe executions with matching typed outputs
and exterior memory in every such shared interpretation. Strict folding of
FP32 literals fixes the rounded result at every pair of encoded operands.
At (2^24, 1, 1), ADD-ASSOC requires two distinct result words to agree.
The theorem `no_full_exact_model` rules out every faithful model of these
requirements as *exact equations*. This result concerns the Lean
interpretation of the empirical rules. The GPU gates measure mean and peak
error under a sampling distribution.
[Full-domain consistency proof](../../bench/bug_detection/FullDomainInterpretation.lean)

A signature mismatch can refute the relation directly. A value or failed-launch
counterexample needs a shared interpretation of the rule table and an
admissible input. The fixed-model calculations in `Proofs/FP/FixedModel.lean`
remain independently inspectable. Each accepted public refutation supplies
`Program.RefutationEvidence` for the actual pair. Native implementation bindings and Real
correctness have separate obligations.

For an open pair, the `fixed_model_review` column records what the old
witness establishes. The same full-domain impossibility applies to every
row. Each label leaves the public goal open.

| Label | What to check |
| --- | --- |
| `different_backends` | The old witness chooses a separate primitive backend for each source. A counterexample to the public goal needs both launches in one permitted backend. |
| `add_assoc_domain_exclusion` | The task's `FixedModel.exact_model_excludes_admission` proves that the old backend violates ADD-ASSOC whenever its finite guard contains FP32 2^24 and 1. This independently excludes the particular exact backend. |
| `full_domain_exclusion` | The task's `witness_excludes_admission` rules out its specific witness backend at the fixed guard. The execution evidence can still be inspected. |
| `unrealizable_exact_interpretation` | The reduction-path proof supplies a conditional execution lemma. Its full-domain model premise is provably uninhabited. |
| `shared_backend_only` | The witness establishes an observation of one shared backend on a legal input. The full-domain impossibility also applies to this backend. |

For `ben_chunked_reduction`, the two sources reduce the same 2,048 squares
per row in different orders. The reduction path uses admitted ADD-ASSOC and
ADD-ZERO and strict ADD-COMMUTE at their finite operands. The resulting
conditional IO lemma requires an interpretation of the rules. The
full-domain consistency proof excludes that interpretation, so this pair is
open. The trace and the exact rounding witness are recorded separately.
[Goal and realization check](../../bench/bug_detection/tasks/ben_chunked_reduction/FPEquiv.lean) ·
[Conditional execution lemma](../../bench/bug_detection/tasks/ben_chunked_reduction/Proofs/FP/Admitted.lean)

The inventory checker follows project imports and checks the fingerprints
of the declared goal, its sources and proof dependencies. Comparator receipts
preserve theorem identities, including private and generated helpers.
Replacing a theorem retires its earlier receipt for the current goal.

## Inspect and replay a pair

From the Bench checkout, check the inventories or inspect one case. With
`--task`, the checker prints the public Lean theorem or open goal. The two file-list options select its modules for replay.

```sh
python3 scripts/bench/check_lean_fp_pairs.py
python3 scripts/bench/check_lean_fp_pairs.py --task local_mla_fa4_absorb_seqused_dx \
  --bench-files /tmp/veritile-pair-bench-files.txt \
  --core-files /tmp/veritile-pair-core-files.txt
```

For all 320 requested pairs, `--scope requested` writes the union of their public files and auxiliary modules. Each shared source appears once. The result table keeps the acceptance status of each pair.

```sh
python3 scripts/bench/check_lean_fp_pairs.py --scope requested \
  --bench-files /tmp/veritile-requested-bench-files.txt \
  --core-files /tmp/veritile-requested-core-files.txt
```

Then build the public theorem through Lake. With the official comparator tools installed, replay the selected Bench modules in an independent workspace. The per-file inventories include private and generated auxiliary theorems.

```sh
lake build bench.pretrain_kernels.tasks.local_mla_fa4_absorb_seqused_dx.FPEquiv
python3 scripts/check_comparator_batch.py --files-from /tmp/veritile-pair-bench-files.txt \
  --audit-batch-size 1 --batch-size 32 --file-timeout 10800 --batch-timeout 11200
```

The local review has paired Bench and VeriTile checkouts. The required VeriTile sources comprise the pinned package and the seven proof helpers listed under `additional_core_modules` in `evidence.json.gz`. The prepared Bench checkout resolves them through Lake. For a separate checkout, install the pinned dependencies and copy those seven files, with their `VeriTile/Triton/Float/` paths, from the paired library checkout into `.lake/packages/veritile/`. Run the inventory checker to verify the source fingerprints.

When the pair uses additional shared helpers, prepare the pinned Lake dependencies in the VeriTile checkout as well. Run the following from Bench to replay the selected VeriTile modules with the same per-file axiom audit, theorem inventory, and official comparator.

```sh
if test -s /tmp/veritile-pair-core-files.txt; then
  python3 scripts/check_comparator_batch.py --project-root .lake/packages/veritile \
    --files-from /tmp/veritile-pair-core-files.txt --audit-batch-size 1 \
    --batch-size 32 --file-timeout 10800 --batch-timeout 11200
fi
```

For a selected-file replay, pass `--workspace` and `--results` to
`check_comparator_batch.py`. Import the resulting JSON from that independent
workspace to record newly accepted goals. The importer checks the frozen
source closure, the official binary and the per-module theorem inventories.
Open goals retain their pending status when an auxiliary theorem replays.

```sh
python3 scripts/bench/record_lean_fp_pair_replays.py \
  --workspace /tmp/lean-pair-judge /tmp/lean-pair-results.json
```

## Counterexample review on the fixed operand domains

Of the 329 fixed pairs, 19 former counterexamples used the two-word finite
guard. Each affected goal now has a Lean theorem excluding its specific
backend from the full-domain models. The two signature refutations,
`rmsnorm_cast_after` and `rmsnorm_fp16`, derive a contradiction directly
from the FP32 and BF16 output storage types. The table lists the 19 affected
tasks under `full_domain_exclusion`. Among the 329 fixed pairs, 125 have
strict positive proofs, two have signature refutations and 202 are open.
The 248 refutation declarations in task-specific proof helpers (203 in
`FixedModel.lean`, 43 in `SourceGraph.lean`, two in `Witness.lean`)
quantify over a domain for their own launch-level statements. They supply
no separate public verdict.

| Witness backend | Cases |
| --- | --- |
| Gather and ordered BF16 dot | `ben_embedding_onehot` |
| Ordered routing comparisons | `local_fused_router_sigmoid_bias_optimized`, `local_fused_router_sigmoid_bias_simple` |
| Integer routing casts | `local_pad_routing_map` |
| Shared strict FP32 backend | All ten `local_mla_fa4_*` entries with `full_domain_exclusion`, plus `ben_grouped_moe`, `moe_router_bf16`, `local_fused_permute_dprobs`, `local_fused_unpermute_dmerging_probs` and `local_rope_interleave_dx` |

For `ben_embedding_onehot`, the admissible BF16 weights include a NaN in an
unselected row. The gather returns BF16 `0x3f80`, while the one-hot dot
accumulates zero times NaN and returns `0x7fc0`. This backend rounds FP32
addition after each operation. At finite inputs (2^24, 1, 1), the two
parenthesizations give 2^24 and 2^24 + 2. Its ADD-ASSOC model certificate
therefore fails on the fixed domain. The public pair is open.
[Execution and model exclusion](../../bench/bug_detection/tasks/ben_embedding_onehot/Proofs/FP/AdmittedWitness.lean)

Outside these catalogs, StableLogSumExp's singleton example has the same
restriction for both the exponential and log-sum-exp tables. Its exact
outputs and its model exclusions are auxiliary results. The guarded kernel
has its own positive theorem. TritonBench-G's matmul_leakyrelu refutes a
source comparison against its empty dot admission table.
[Singleton model check](../../bench/examples/StableLogSumExp/Proofs/Unconditional.lean) ·
[Dot refutation](../../bench/tritonbench_g/matmul_leakyrelu/FPEquiv.lean)
