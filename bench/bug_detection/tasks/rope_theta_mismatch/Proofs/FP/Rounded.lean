import bench.support.FP.Lemmas.RotaryPair.RoundedOnes
import bench.support.FP.Lemmas.RotaryAngle.RoundedGeneric
import bench.support.FP.Lemmas.RotaryAngle.AngleSafety
import bench.bug_detection.tasks.rope_theta_mismatch.Proofs.FP.AngleOutput
import bench.bug_detection.tasks.rope_theta_mismatch.IO
import bench.bug_detection.tasks.rope_theta_mismatch.FPEquiv

/-! `rope_theta_mismatch` is inequivalent under the rule table. The
counterexample is the all-ones input in the backend that never rounds: in row
1, column 1 both sides store `cos θ - sin θ`, with `θ = 10000^(-1/64)` on the
original and the smaller `θ = 1000000^(-1/64)` on the candidate, and
`cos θ - sin θ` is strictly decreasing on `[0, 1]`. -/
namespace VeriTile.Bench.BugDetection.rope_theta_mismatch.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact
open VeriTile.Triton.FP.RotaryPair (offset)
open VeriTile.Triton.FP.RotaryPair.Ones (ones input_one cells_ne)
open VeriTile.Triton.FP.RotaryAngle
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem original_source : Kernels.original = source .reference 256 16 := by rfl
theorem candidate_source : Kernels.candidate = source .newTheta 256 16 := by rfl

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (fun i => Fin.elim0 i)
  exact fun _ => Ext.fin 1

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 32768 else 0

theorem q_bound : bounds "q" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem out_bound : bounds "out" = 32768 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    change TileIndex [32768] at j
    change TileShape.linearIndex [32768] j < bounds "q"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,q_bound] using j.1.isLt
  · intro o j _
    fin_cases o
    change TileIndex [32768] at j
    change TileShape.linearIndex [32768] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,out_bound] using j.1.isLt
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  exact ⟨1, rfl, by norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals ones := by
  intro i j _
  fin_cases i
  rfl

def left : State Ext := (Generic.execution back .reference 256 16 ones).val
def right : State Ext := (Generic.execution back .newTheta 256 16 ones).val

theorem safe_side (v : Variant) :
    Safety.traceSafeList back bounds (source v 256 16).surfaceBody ones :=
  Generic.safe back v 256 16 bounds (by rw [q_bound]) (by rw [out_bound]) ones

theorem safe_left : ScheduleSafe bounds [job Kernels.original exact plans] ones := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody ones
  rw [original_source]; exact safe_side _

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate exact plans] ones := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody ones
  rw [candidate_source]; exact safe_side _

theorem run_left : runSchedule [job Kernels.original exact plans] ones = some left := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody ones = some left
  rw [original_source]; exact (Generic.execution back .reference 256 16 ones).property

theorem run_right : runSchedule [job Kernels.candidate exact plans] ones = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody ones = some right
  rw [candidate_source]; exact (Generic.execution back .newTheta 256 16 ones).property

/-- The exact output in row 1, column 1 for base `b`. -/
def value (b : ℝ) : ℝ :=
  1 * Real.cos (((1 % 16 : ℕ) : ℝ) * b ^ (-2.0 * ((1 % 64 : ℕ) : ℝ) / 128.0)) +
    -1 * Real.sin (((1 % 16 : ℕ) : ℝ) * b ^ (-2.0 * ((1 % 64 : ℕ) : ℝ) / 128.0))

theorem scalar_ones (v : Variant) (hv : v = .reference ∨ v = .newTheta) :
    Generic.scalarResult back v 16 ones 1 1 = Ext.fin (value (theta v)) := by
  have d128 : (128.0:ℝ) ≠ 0 := by norm_num
  have pos : (0:ℝ) < theta v := by rcases hv with rfl | rfl <;> norm_num [theta]
  rcases hv with rfl | rfl <;>
    simp only [Generic.scalarResult, Generic.phase, Generic.frequency, Generic.scaledExponent,
      input_one, back_mul, back_div _ _ _ _ d128, back_pow _ _ _ _ pos, back_literal, back_cast,
      back_fromNat, back_neg, back_cos, back_sin, back_add, value, if_true,
      show (1:ℕ) < 64 by decide]

theorem values_ne : value (theta .reference) ≠ value (theta .newTheta) := by
  have e : (-2.0 * (((1 % 64 : ℕ) : ℝ)) / 128.0 : ℝ) = -(1/64) := by norm_num
  have lt : (1000000.0:ℝ) ^ (-(1/64 : ℝ)) < (10000.0:ℝ) ^ (-(1/64 : ℝ)) :=
    Real.rpow_lt_rpow_of_neg (by norm_num) (by norm_num) (by norm_num)
  have p2 : (0:ℝ) < (1000000.0:ℝ) ^ (-(1/64 : ℝ)) := Real.rpow_pos_of_pos (by norm_num) _
  have le1 : (10000.0:ℝ) ^ (-(1/64 : ℝ)) ≤ 1 :=
    Real.rpow_le_one_of_one_le_of_nonpos (by norm_num) (by norm_num)
  have hpi : (1:ℝ) < Real.pi / 2 := by linarith [Real.pi_gt_three]
  have c := Real.cos_lt_cos_of_nonneg_of_le_pi_div_two p2.le (by linarith) lt
  have s := Real.sin_lt_sin_of_lt_of_le_pi_div_two (by linarith) (by linarith) lt
  simp only [value, theta, e, Nat.one_mod, Nat.cast_one, one_mul]
  intro h; linarith

def spot : TileIndex [32768] := (⟨129, by decide⟩, PUnit.unit)

theorem cell_at (v : Variant) (hv : v = .reference ∨ v = .newTheta) :
    (Generic.execution back v 256 16 ones).val.mem "out" 129 =
      Cell.mk .bf16 (Ext.fin (value (theta v))) := by
  have h := Generic.output_cell back v 256 16 ones (⟨1, by decide⟩,⟨1, by decide⟩,PUnit.unit)
  rw [scalar_ones v hv] at h
  exact h

theorem left_cell : left.mem "out" 129 = Cell.mk .bf16 (Ext.fin (value (theta .reference))) := by
  unfold left; exact cell_at _ (Or.inl rfl)

theorem right_cell : right.mem "out" 129 = Cell.mk .bf16 (Ext.fin (value (theta .newTheta))) := by
  unfold right; exact cell_at _ (Or.inr rfl)

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 129 = Cell.mk .bf16 (Ext.fin (value (theta .reference))))
    (hr : b.mem "out" 129 = Cell.mk .bf16 (Ext.fin (value (theta .newTheta)))) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 129) ≠ mapCell id (b.mem "out" 129)
  rw [hl, hr]
  exact cells_ne values_ne

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨exact, exact_admitsTable, plans, vals, trivial, standard_inputs, bounds, ones, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, spot, trivial, observed_ne left right left_cell right_cell⟩

end
end VeriTile.Bench.BugDetection.rope_theta_mismatch.Rounded
