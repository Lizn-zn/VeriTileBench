# ben_layernorm_welford — left OPEN (2026-12-03)

## Classification: kept OPEN — missing numerical condition (rule 1)

**Correction (2026-12-03, later the same day):** the condition first recorded here, exact
conversion of small integers, is **not sufficient**.

- Under a general rounding that admits the table, the original and the candidate round *different* real expressions:
  - the original computes a two-pass sum over 2048 elements;
  - the candidate computes eight 256-element sums followed by Chan's combination.
- Their errors differ even when every integer constant is exact. The bf16 store can then land on different sides of a tie.
- So "integer exactness ⇒ equivalent" holds only when the arithmetic itself is exact.

**Missing condition (sufficient):** `PathExact r` — on moderate values, fp32 arithmetic does not round:
`r.round k (some .fp32) .real x = .fin x` for `k ∈ {none, some .divFull}` and every |x| ≤ 2^62.
Only `rsqrt` (a library rounding) and the bf16 casts may round, and both kernels apply them to
equal arguments. The exact backend `RoundedExt.exact` satisfies the condition together with the table
(`CondValues.pathExact_exact`), so the condition is not vacuous.

**Conditional theorem (proved, 2026-12-03):** `Proofs/FP/CondEquivalent.lean`,
`CondEquivalent.equivalent : pair.EquivalentFor (fun r => AdmitsTable r ∧ PathExact r)`.
Axioms: propext, Quot.sound, Classical.choice. Not imported by `All.lean`.

| File | Content |
|---|---|
| `CondValues` | the condition; exact add/sub/mul/div/literal/fromNat/cast; exact addition trees for any reduction plan; the real identities of Chan's merge (`merge_mean`, `merge_m2`) |
| `CondRun` | both kernels run and are memory safe over any primitive algebra; candidate split into prefix, chunk body and suffix |
| `CondStats` | input data, the exact row sums `S` and squared deviations `Q`, bounds, exact loads and row sums |
| `CondLoop` | after the first chunk and after every later chunk, `mean = S/n` and `m2 = Q` exactly |
| `CondEquivalent` | the seven-chunk loop; both kernels store the same words; frames; the public statement |

Without the condition the pair stays undecided: no admissible rounding is known that separates the
stores, and the table alone does not force agreement.

Neither `equivalenceProblem` nor `inequivalenceProblem` is proved, by decision.

**No counterexample.** Under the standard witness rounding
(`nearestExactSingle`: fp32-tagged arithmetic exact, everything else
round-to-nearest):

- Chan's chunk combination
  `mean + δ·(256/total)`, `m2 + m2c + δ²·(count·256/total)`
  equals the two-pass mean and sum of squares exactly.
- All integer constants (256 … 2048, `count·256 ≤ 458752`) are representable.
- Both kernels therefore feed the same value to `rsqrt` and store identical bf16
  outputs.

The existing `Proofs/FP` files are an older witness that relied on overflow.
The standard input bound `2^15` now excludes that witness.

**No equivalence proof.** `≡[R]` quantifies over every rounding that admits the
table. Two facts block a proof:

- The candidate's weights are `fromNat`/literal conversions,
  `r.round none (some .fp32) .real n`. Matching them with the original's single
  `2048` needs these integers to lie on the rounding's grid
  `r.grid (some .fp32) .real`, so that for example `round 512 = round 256 ⊕ round 256`.
- The `Rounding` axioms and `AdmitsTable` do not state this. FMA contraction
  together with mul-one, odd and `near` gives `|a ⊗ b − a·b| ≲ tiny` and
  `|round 1 − 1| ≲ 2^-270`. It does not give exactness, and a residual error
  could still flip the final bf16 store at a tie.

Settling the task needs a general theorem: "an admissible rounding converts
small integers exactly". The same theorem would also unlock other benign pairs
whose two kernels use different integer constants.

## Numerical check (2026-12-05, RTX 4090, Triton 3.8.0, torch 2.14.1+cu132)

Both kernels were written as Triton kernels statement by statement from `Kernels.lean`. They were run on
7 input distributions with 200 launches each (3,200 rows, 6,553,600 outputs per distribution), at
`num_warps` = 4, 8 and 16, and the stored bf16 bits were compared.

- The candidate as first written did not compile in Triton. `delta` was first a `[16,256]` tile and
  was then reassigned a `[16,1]` value inside the loop, which Triton rejects ("Loop-carried variable
  delta has initial type <[16,256]> but is re-assigned to <[16,1]>"). See the fix below.
- `PathExact` fails on the GPU. The value fed to `rsqrt` differs in 56–80% of rows, with relative error
  ≤ 1.1e-6.
- Stored bf16 outputs differ in every distribution:

  | inputs | differing outputs / 6,553,600 |
  |---|---|
  | N(0,1) | 61–63 |
  | N(0,1)+0.1 | 74–76 |
  | integers in [-8,8] | 55 |
  | uniform ±2^15 | 63–73 |
  | 4 outlier columns of 3000 | 298–349 |
  | N(0,1)+100 | 12,983 |
  | 0.01·N(0,1)+3 | 75,902 |

- Every difference is at most one bf16 spacing at `max(|y|, 1)`. The maximum absolute difference is
  0.0156, one spacing for |y| in [2,4). Where |y| < 0.5, it is ≤ 0.002.
- `num_warps` barely changes the counts.

So on the GPU the pair agrees only up to rounding, not bit for bit, and the condition is genuinely
needed. IEEE nearest is not a model of the rule table (it fails `FmaContract`), so these runs are not a
formal refutation.

## Candidate fixed to compile in Triton (2026-12-05)

In `Kernels.candidate`, the pre-loop deviation tile is renamed from `delta` to `dv`
(`dv = v - mean; m2 = tl.sum(dv * dv, ...)`). It is not read after `m2` is computed, so the
semantics are unchanged. This is the form used in the GPU run above.

The source mirror in `Proofs/FP/Source.lean` was updated to match. Every module of the task, the
dependent `attn_qknorm_wrong_dim` and `bench.bug_detection.Validation` build again.
`CondEquivalent.equivalent` still has clean axioms.
