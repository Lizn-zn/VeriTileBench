import bench.bug_detection.tasks.ben_rope_complex.Proofs.FP.Generic
import bench.bug_detection.tasks.ben_rope_complex.FPEquiv
import bench.support.FP.Lemmas.IndexBounds.ReadBounds

/-! `ben_rope_complex` (split-half RoPE with a negated partner versus the
complex product `x·cos − z·sin`) is equivalent under the rule table.

Negation is exact, and every admissible rounding is odd:
`round(−v) = −round(v)`. Hence `round((−z)·sin) = −round(z·sin)`, and
`round(a + (−b))` is literally `round(a − b)`. The rest of the two kernels is
identical, so every output cell agrees under every rounding. -/
namespace VeriTile.Bench.BugDetection.ben_rope_complex.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open VeriTile.Triton.FP.RotaryPair (offset matrix_bound)
open VeriTile.Triton.FP.RopeComplex (source)
open VeriTile.Triton.FP.RopeComplex.Generic (execution result execution_mem safe)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 13000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem original_source : Kernels.original.surfaceBody = (source Bool.false 256 16).surfaceBody := rfl
theorem candidate_source : Kernels.candidate.surfaceBody = (source Bool.true 256 16).surfaceBody := rfl

/-- Negating a factor negates the exact product, infinities included. -/
theorem mul_neg_left (a b : Ext) : (a.neg).mul b = (a.mul b).neg := by
  rcases a with x|_|_|_ <;> rcases b with y|_|_|_ <;>
    simp [Ext.neg, Ext.mul, Ext.isZero, Ext.positive]
  all_goals (split_ifs <;> (try simp_all) <;> (try linarith))
  all_goals (rename_i h0 h1 h2; exact h0 (le_antisymm h2 h1))

/-- Rounding commutes with negation (`odd`); non-finite values pass through. -/
theorem apply_neg (r : Rounding) (p : Option ComputeDType) (d : FloatDType) (e : Ext) :
    r.apply none p d e.neg = (r.apply none p d e).neg := by
  cases e <;> simp [Rounding.apply, Ext.neg, r.odd]

/-- The negated-partner sum is the complex difference. -/
theorem matched_products (r : Rounding) (plans : Plans) (x co z si : Ext) :
    let M := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
    M.binary (some .fp32) .real .add (M.binary (some .fp32) .real .mul x co)
      (M.binary (some .fp32) .real .mul (M.unary (some .fp32) (.neg .real) z) si) =
    M.binary (some .fp32) .real .sub (M.binary (some .fp32) .real .mul x co)
      (M.binary (some .fp32) .real .mul z si) := by
  intro M
  have hmul : ∀ a b, M.binary (some .fp32) .real .mul a b = r.apply none (some .fp32) .real (a.mul b) := by
    intro a b; simp [M, FP.ScalarReduction.algebra, algebraOf, binaryExact]
  have hadd : ∀ a b, M.binary (some .fp32) .real .add a b = r.apply none (some .fp32) .real (a.add b) := by
    intro a b; simp [M, FP.ScalarReduction.algebra, algebraOf, binaryExact]
  have hsub : ∀ a b, M.binary (some .fp32) .real .sub a b = r.apply none (some .fp32) .real (a.add b.neg) := by
    intro a b; simp [M, FP.ScalarReduction.algebra, algebraOf, binaryExact]
  have hneg : M.unary (some .fp32) (.neg .real) z = z.neg := rfl
  rw [hneg, hmul, hmul, hmul, hadd, hsub, mul_neg_left, apply_neg]

theorem same_result (r : Rounding) (plans : Plans) (sequence : Nat) (s : State Ext) (rr j : Nat) :
    result (FP.ScalarReduction.algebra (algebraOf r plans) plans.sums) Bool.false sequence s rr j =
      result (FP.ScalarReduction.algebra (algebraOf r plans) plans.sums) Bool.true sequence s rr j := by
  have m := matched_products r plans
  try simp only at m
  by_cases active : j<128 <;> by_cases first : j<64 <;>
    simp only [result, VeriTile.Triton.FP.RotaryPair.Generic.scalarResult, VeriTile.Triton.FP.RotaryPair.rotationHalf,
      VeriTile.Triton.FP.RotaryPair.rotationPeer, VeriTile.Triton.FP.RotaryPair.rotateFirst,
      VeriTile.Triton.FP.RotaryPair.activeWidth, Bool.false_eq_true, decide_eq_true_eq,
      ↓reduceIte, active, first, if_true, if_false, m]

theorem outside_writes (M : Algebra Ext) (candidate : Bool) (rows sequence : Nat) (s : State Ext)
    (region : RegionName) (off : Nat)
    (outside : region ≠ "out" ∨ ∀ i : TileIndex [rows,128], off ≠ offset i) :
    (execution M candidate rows sequence s).val.mem region off = s.mem region off := by
  rw [execution_mem]
  apply State.scatter_frame
  rcases outside with h|h
  · exact Or.inl h
  · exact Or.inr (fun i _=>h i)

alias bound_of_lanes := VeriTile.Bench.Lemmas.IndexBounds.count_le_of_lanes

theorem bounds_from_io {vals : (IO.FP.io Ext).Inputs} {bounds : RegionName → Nat}
    (h : (IO.FP.io Ext).InBounds bounds vals) :
    32768≤bounds "q" ∧ 32768≤bounds "out" := by
  constructor
  · apply bound_of_lanes
    intro i
    have bound : TileShape.linearIndex [32768] (i,PUnit.unit) < bounds "q" := h.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using bound
  · apply bound_of_lanes
    intro i
    have bound : TileShape.linearIndex [32768] (i,PUnit.unit) < bounds "out" := h.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using bound

theorem frame_from_io {vals : (IO.FP.io Ext).Inputs} {region : RegionName} {off : Nat}
    (out : (IO.FP.io Ext).Outside vals region off) :
    region ≠ "out" ∨ ∀ i : TileIndex [256,128], off ≠ offset i := by
  by_cases inside : off<32768
  · let i : TileIndex [32768] := (⟨off,inside⟩,PUnit.unit)
    have lane : region ≠ "out" ∨ off ≠ TileShape.linearIndex [32768] i := out.1 (0 : Fin 1) i trivial
    have addr : TileShape.linearIndex [32768] i = off := by
      simp [i,TileShape.linearIndex,TileShape.product]
    rw [addr] at lane
    exact Or.inl (lane.resolve_right (not_not_intro rfl))
  · right
    intro i equal
    have h : offset i < 32768 := matrix_bound i.1 i.2.1
    omega


theorem run_pair (r : Rounding) (plans : Plans) (seed : State Ext) :
    let M := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
    ∃ l rr, run M (source Bool.false 256 16).surfaceBody seed = some l ∧
      run M (source Bool.true 256 16).surfaceBody seed = some rr ∧ l.mem = rr.mem ∧
      (∀ (region : RegionName) (off : Nat), (region ≠ "out" ∨ ∀ i : TileIndex [256,128], off ≠ offset i) →
        l.mem region off = seed.mem region off ∧ rr.mem region off = seed.mem region off) := by
  intro M
  refine ⟨(execution M Bool.false 256 16 seed).val, (execution M Bool.true 256 16 seed).val,
    (execution M Bool.false 256 16 seed).property, (execution M Bool.true 256 16 seed).property, ?_, ?_⟩
  · rw [execution_mem, execution_mem]
    have h : result M Bool.false 16 seed = result M Bool.true 16 seed := by
      funext rr j; exact same_result r plans 16 seed rr j
    rw [h]
  · intro region off outside
    exact ⟨outside_writes _ Bool.false 256 16 seed region off outside,
      outside_writes _ Bool.true 256 16 seed region off outside⟩

theorem equivalent : pair.Equivalent := by
  refine pair.equivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  intro r _ plans vals _ _ bounds boundedIO s _
  obtain ⟨hq,hout⟩ := bounds_from_io boundedIO
  let seed := (job Kernels.original r plans).initial s
  have seedR : (job Kernels.candidate r plans).initial s = seed := rfl
  obtain ⟨left, right, runL, runR, memory, frames⟩ := run_pair r plans seed
  refine ⟨?_,?_,left,right,?_,?_,?_,?_,?_⟩
  · rw [scheduleSafe_singleton]
    simpa [pair,job,Invocation.Safe,TraceSafe,original_source] using
      safe (FP.ScalarReduction.algebra (algebraOf r plans) plans.sums) Bool.false 256 16 bounds hq hout seed
  · rw [scheduleSafe_singleton, Invocation.Safe, seedR]
    simpa [pair,job,TraceSafe,candidate_source] using
      safe (FP.ScalarReduction.algebra (algebraOf r plans) plans.sums) Bool.true 256 16 bounds hq hout seed
  · rw [runSchedule_singleton]
    simpa [pair,job,Invocation.run,FP.Structural.exec,original_source] using runL
  · rw [runSchedule_singleton, Invocation.run, seedR]
    simpa [pair,job,FP.Structural.exec,candidate_source] using runR
  · intro o j _
    let address := (IO.FP.io Ext).write o vals j
    let region := ((IO.FP.io Ext).outputs[o]).buf
    exact congrArg (mapCell id) (congrFun (congrFun memory region) address)
  · intro region off exterior
    exact (frames region off (frame_from_io exterior)).1.trans
      (congrFun (congrFun (Invocation.initial_mem _ s) region) off)
  · intro region off exterior
    exact (frames region off (frame_from_io exterior)).2.trans
      (congrFun (congrFun (Invocation.initial_mem _ s) region) off)

#axiomsClean equivalent
end
end VeriTile.Bench.BugDetection.ben_rope_complex.Rounded
