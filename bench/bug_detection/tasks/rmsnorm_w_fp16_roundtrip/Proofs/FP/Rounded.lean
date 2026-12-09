import bench.support.FP.Rounded.Model
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.bug_detection.tasks.rmsnorm_w_fp16_roundtrip.Proofs.FP.Model
import bench.bug_detection.tasks.rmsnorm_w_fp16_roundtrip.IO
import bench.bug_detection.tasks.rmsnorm_w_fp16_roundtrip.FPEquiv
import bench.support.FP.Lemmas.RMSNorm.Rounded
set_option autoImplicit false
/-! `rmsnorm_w_fp16_roundtrip` (the fp32 weight passes through fp16) is
inequivalent under the rule table. The counterexample keeps fp32 arithmetic
exact and rounds everything else to nearest (ties to even). The weight
4113/4096 = 1 + 2^-8 + 2^-12 is an fp32 value that fp16 cannot hold; rounding it
to fp16 moves the product across a bf16 rounding boundary. -/
namespace VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.Rounded
open VeriTile.Bench.Lemmas.RMSNorm VeriTile.Bench.Lemmas.RMSNorm.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.SourceGraph VeriTile.Bench.Lemmas.RMSNorm.SourceGraph
open VeriTile.Bench.Nearest
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

/-! Arithmetic in the fp32 slot is exact. -/
theorem back_mul_inf (c : ℝ) (hc : 0 < c) :
    back.binary (some .fp32) .real .mul .posInf (.fin c) = .posInf := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, binaryExact, Ext.mul, Ext.isZero, Ext.positive, hc, hc.ne']
theorem back_widen_inf (p s d) : back.cast p s d .posInf = .posInf := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat]
/-! ### The witness: every input element one, every weight 4113/4096 -/

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))
  · exact fun _ => Ext.fin 1
  · exact fun _ => Ext.fin w

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 32768 else 0

theorem x_bound : bounds "x" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem w_bound : bounds "weight" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem y_bound : bounds "out" = 32768 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [32768] at j
      change TileShape.linearIndex [32768] j < bounds "x"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,x_bound] using j.1.isLt
    · change TileIndex [2048] at j
      change TileShape.linearIndex [2048] j < bounds "weight"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,w_bound]
      exact Nat.lt_trans j.1.isLt (by decide)
  · intro o j _
    fin_cases o
    change TileIndex [32768] at j
    change TileShape.linearIndex [32768] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,y_bound] using j.1.isLt
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact ⟨1, rfl, by norm_num [standardBound]⟩
  · exact ⟨w, rfl, by norm_num [standardBound, w]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i <;> rfl

theorem rr_le : rr ≤ 2 := rr_le_one.trans (by norm_num)

/-- The two stored values differ: the candidate rounds down to 1, the original
up to `129/128`. -/
theorem stored_lt : roundP 8 (257 / 256 * (1 * rr)) < roundP 8 (w * (1 * rr)) := by
  have zb := z_bounds
  -- candidate: at most the midpoint 257/256, which rounds (tie to even) to 1
  have mid : roundP 8 (257 / 256 : ℝ) = 1 := by
    have h := roundP_unit (p := 8) (by norm_num) (x := (257 / 256 : ℝ)) (by norm_num) (by norm_num) 128
      (rne_unique _ _ (Or.inr ⟨by norm_num, by decide⟩))
    rw [h]; norm_num
  have c : roundP 8 (257 / 256 * (1 * rr)) ≤ 1 := by
    have := roundP_mono (p := 8) (by norm_num) (show (257 / 256 : ℝ) * (1 * rr) ≤ 257 / 256 by nlinarith [zb.2])
    rw [mid] at this; exact this
  -- original: above 8225/8192, which rounds to 129/128
  have up : roundP 8 (8225 / 8192 : ℝ) = 129 / 128 := by
    have h := roundP_unit (p := 8) (by norm_num) (x := (8225 / 8192 : ℝ)) (by norm_num) (by norm_num) 129
      (rne_unique _ _ (Or.inl (by norm_num [abs_lt])))
    rw [h]; norm_num
  have small : (2 : ℝ) ^ (-(19 : ℤ)) = 1 / 524288 := by norm_num
  have o : (129 / 128 : ℝ) ≤ roundP 8 (w * (1 * rr)) := by
    have ge : (8225 / 8192 : ℝ) ≤ w * (1 * rr) := by
      have := zb.1; rw [small] at this
      have : (8225 / 8192 : ℝ) ≤ w * (1 - 1 / 524288) := by norm_num [w]
      nlinarith [show (0 : ℝ) < w by norm_num [w]]
    have := roundP_mono (p := 8) (by norm_num) ge
    rw [up] at this; exact this
  linarith

/-! ### Assembly -/

theorem original_source : Kernels.original = source Bool.false 16 2048 2048.0 := by rfl
theorem candidate_source : Kernels.candidate = source Bool.true 16 2048 2048.0 := by rfl

theorem cell_ne :
    mapCell id (Cell.mk .bf16 (Ext.fin (roundP 8 (w * (1 * rr))))) ≠
      mapCell (α := Ext) id (Cell.mk .bf16 (Ext.fin (roundP 8 (257 / 256 * (1 * rr))))) := by
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  exact absurd values (ne_of_gt stored_lt)

theorem safe_side (c : Bool) :
    Safety.traceSafeList back bounds (source c 16 2048 2048.0).surfaceBody start :=
  Generic.safe back c 16 2048 2048.0 bounds
    (by rw [x_bound]) (by rw [w_bound]; decide) (by rw [y_bound]) start

theorem safe_left : ScheduleSafe bounds [job Kernels.original N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
  rw [original_source]
  exact safe_side Bool.false

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
  rw [candidate_source]
  exact safe_side Bool.true

theorem run_left : runSchedule [job Kernels.original N plans] start = some left := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody start = some left
  rw [original_source]
  exact (Generic.execution back Bool.false 16 2048 2048.0 start).property

theorem run_right : runSchedule [job Kernels.candidate N plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]
  exact (Generic.execution back Bool.true 16 2048 2048.0 start).property

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin (roundP 8 (w * (1 * rr)))))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin (roundP 8 (257 / 256 * (1 * rr))))) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  exact cell_ne

/-- Headline: routing the weight through fp16 is inequivalent under the rule
table, on an input within the standard bound. fp32 arithmetic is exact and
every conversion and library function rounds to nearest, ties to even. With
weight `1 + 2^-8 + 2^-12` the original stores `129/128` or more, while the
candidate, whose weight became `1 + 2^-8`, stores at most `1`. -/
theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right left_cell right_cell⟩

theorem not_equivalent : ¬ pair.Equivalent := pair.exclusive inequivalent

#print axioms inequivalent
#print axioms not_equivalent
end
end VeriTile.Bench.BugDetection.rmsnorm_w_fp16_roundtrip.Rounded

