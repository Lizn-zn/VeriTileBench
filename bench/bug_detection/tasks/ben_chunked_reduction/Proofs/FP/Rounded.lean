import bench.support.FP.Rounded.SumBound
import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Admitted
import bench.bug_detection.tasks.ben_chunked_reduction.FPEquiv

/-! `ben_chunked_reduction` (one-pass sum of squares versus eight chunks
accumulated in reverse) is equivalent under the rule table, on inputs within
the standard bound. -/
namespace VeriTile.Bench.BugDetection.ben_chunked_reduction.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open FP.Equational FP.ReductionSchedule FP.ChunkedReduction
open VeriTile.Bench.BugDetection.ben_chunked_reduction
open VeriTile.Bench.BugDetection.ben_chunked_reduction.ChunkPlan
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset matrix_bound)
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic (sumSquares widenedInput)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000

open private executions bounds_of_io outside_output from
  bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Admitted
open private rows_ext chunk_value from
  bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.ChunkPlan

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

/-- Magnitude bound for one squared input. -/
abbrev K : ℝ := (2 : ℝ) ^ (36 : ℕ)

theorem std_eq : standardBound = (2 : ℝ) ^ (15 : ℕ) := by
  simp only [standardBound]; norm_cast

/-- A bounded input, widened and squared in fp32, is a bounded representable value. -/
theorem leaf (r : Rounding) (dots) (y : ℝ) (hy : |y| ≤ standardBound) :
    ∃ a, a ∈ r.grid (some .fp32) .real ∧
      FP.ScalarArithmetic.mul (algebraOf r dots)
        ((algebraOf r dots).cast (some .fp32) .bf16 .real (.fin y))
        ((algebraOf r dots).cast (some .fp32) .bf16 .real (.fin y)) = .fin a ∧ |a| ≤ K := by
  have u1 : u32 ≤ 1 := u32_le.trans (by norm_num)
  have t1 := t32_le_one
  rw [std_eq] at hy
  have ny := abs_nonneg y
  obtain ⟨x, hx⟩ := r.finite none (some .fp32) .real y (by
    show |y| ≤ s32; rw [s32_eq]; exact hy.trans (by norm_num))
  have nx : |x - y| ≤ u32 * |y| + t32 := by simpa [slack] using r.near none (some .fp32) .real y x hx
  have bx : |x| ≤ (2 : ℝ) ^ (17 : ℕ) := by
    have tri : |x| ≤ |x - y| + |y| := by
      calc |x| = |(x - y) + y| := by ring_nf
        _ ≤ _ := abs_add_le _ _
    have : u32 * |y| ≤ |y| := mul_le_of_le_one_left ny u1
    norm_num at hy ⊢; linarith
  have bxx : |x * x| ≤ (2 : ℝ) ^ (34 : ℕ) := by
    rw [abs_mul]
    calc |x| * |x| ≤ (2 : ℝ) ^ (17 : ℕ) * (2 : ℝ) ^ (17 : ℕ) :=
          mul_le_mul bx bx (abs_nonneg x) (by positivity)
      _ = (2 : ℝ) ^ (34 : ℕ) := by norm_num
  obtain ⟨a, ha⟩ := r.finite none (some .fp32) .real (x * x) (by
    show |x * x| ≤ s32; rw [s32_eq]; exact bxx.trans (by norm_num))
  have na : |a - x * x| ≤ u32 * |x * x| + t32 := by
    simpa [slack] using r.near none (some .fp32) .real (x * x) a ha
  refine ⟨a, r.into _ _ _ _ _ ha, ?_, ?_⟩
  · simp [FP.ScalarArithmetic.mul, algebraOf, Rounding.apply, binaryExact, Ext.mul, hx, ha]
  · have tri : |a| ≤ |a - x * x| + |x * x| := by
      calc |a| = |(a - x * x) + x * x| := by ring_nf
        _ ≤ _ := abs_add_le _ _
    have : u32 * |x * x| ≤ |x * x| := mul_le_of_le_one_left (abs_nonneg _) u1
    show |a| ≤ (2 : ℝ) ^ (36 : ℕ)
    have e : (2 : ℝ) ^ (34 : ℕ) * 2 + 1 ≤ (2 : ℝ) ^ (36 : ℕ) := by norm_num
    linarith

/-- Room for 2048 additions of squared inputs below the overflow threshold. -/
theorem room : (1 + u32) ^ (2048 : ℕ) * (2 * ((2048 : ℕ) : ℝ)) * K ≤ s32 := by
  have g := growth_le
  have : (1 + u32) ^ (2048 : ℕ) * (2 * ((2048 : ℕ) : ℝ)) * K ≤ 3 * (2 * ((2048 : ℕ) : ℝ)) * K := by
    gcongr
  refine this.trans ?_
  rw [s32_eq]; norm_num

/-- Headline: the two summation orders are equivalent under the rule table, on
inputs within the standard bound. -/
theorem equivalent : pair.Equivalent := by
  refine pair.equivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  intro r admits plans vals _ std bounds backed initial cells
  let M := algebraOf r plans
  let Bk := FP.ScalarReduction.algebra M plans.sums
  let start := (job Kernels.original r plans).initial initial
  have mem_eq : start.mem = initial.mem := Invocation.initial_mem _ _
  -- every stored input element is a bounded finite value
  have input : ∀ n, n < 32768 → ∃ y, (start.mem "x" n).read .bf16 = Ext.fin y ∧ |y| ≤ standardBound := by
    intro n hn
    obtain ⟨y, hy, hb⟩ : Bounded (vals ⟨0, by decide⟩ ((⟨n, hn⟩ : Fin 32768), PUnit.unit)) :=
      std ⟨0, by decide⟩ ((⟨n, hn⟩ : Fin 32768), PUnit.unit) trivial
    have c := cells ⟨0, by decide⟩ ((⟨n, hn⟩ : Fin 32768), PUnit.unit) trivial
    change initial.mem "x" (TileShape.linearIndex [32768] ((⟨n, hn⟩ : Fin 32768), PUnit.unit)) =
      Cell.mk .bf16 (vals ⟨0, by decide⟩ ((⟨n, hn⟩ : Fin 32768), PUnit.unit)) at c
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] at c
    refine ⟨y, ?_, hb⟩
    rw [mem_eq, c, hy]
    rfl
  -- the two totals agree: a rearrangement of the same sum, licensed by the rule table
  have totals : sumSquares Bk 16 2048 start = candidateTotals Bk 16 2048 256 8 start := by
    apply rows_ext
    intro row
    have leaves : ∀ j : Fin 2048, ∃ a, a ∈ r.grid (some .fp32) .real ∧
        squares M start row j = Ext.fin a ∧ |a| ≤ K := by
      intro j
      obtain ⟨y, hy, hb⟩ := input (row.val * 2048 + j.val) (matrix_bound row j)
      obtain ⟨a, ga, ea, ba⟩ := leaf r plans y hb
      refine ⟨a, ga, ?_, ba⟩
      show FP.ScalarArithmetic.mul M
        (M.cast (some .fp32) .bf16 .real ((start.mem "x" (row.val * 2048 + j.val)).read .bf16))
        (M.cast (some .fp32) .bf16 .real ((start.mem "x" (row.val * 2048 + j.val)).read .bf16)) = _
      rw [hy]; exact ea
    choose a ga ea ba using leaves
    have dom : (path (rowPlan plans.sums 2048 row) (rowPlan plans.sums 256 row)).Domain M (guards r)
        (squares M start row) := by
      intro t ht
      have sizes := rewrite_lanes (path (rowPlan plans.sums 2048 row) (rowPlan plans.sums 256 row))
      have whole : (lanes (rowPlan plans.sums 2048 row).tree).length = 2048 := by
        rw [(plan_lanes _).length_eq, List.length_finRange]
      obtain ⟨y, gy, vy, -, -⟩ := tree_finite r plans (squares M start row) a K 2048 ea ga ba
        (t32_le_one.trans (by norm_num)) room t ((sizes.2 t ht).trans whole.le)
      exact ⟨y, gy, vy⟩
    exact (rewrite_sound r admits.1 plans (squares M start row) _ dom).trans
      (chunk_value M plans.sums start row)
  obtain ⟨hx, hw, ho⟩ := bounds_of_io vals bounds backed
  obtain ⟨left, right, lr, rr, both, lm⟩ :=
    executions (rows := 16) (width := 2048) (piece := 256) (pieces := 8) Bk 2048.0 (by norm_num) start totals
  have leftFrame : (IO.FP.io Ext).Frame vals initial left :=
    fun q a outside => (lm q a (outside_output vals q a outside)).trans (congrFun (congrFun mem_eq q) a)
  refine ⟨?_, ?_, left, right, ?_, ?_, ?_, leftFrame, ?_⟩
  · rw [scheduleSafe_singleton]
    exact VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.safe Bk Bool.false 16 2048 2048.0 bounds hx hw ho start
  · rw [scheduleSafe_singleton]
    exact candidate_safe Bk 16 bounds hx hw ho start
  · rw [runSchedule_singleton]; exact lr
  · rw [runSchedule_singleton]; exact rr
  · intro o j _
    show mapCell _ (left.mem _ _) = mapCell _ (right.mem _ _)
    rw [both]
  · intro q a outside
    exact (congrFun (congrFun both q) a).symm.trans (leftFrame q a outside)

#print axioms equivalent
end
end VeriTile.Bench.BugDetection.ben_chunked_reduction.Rounded
