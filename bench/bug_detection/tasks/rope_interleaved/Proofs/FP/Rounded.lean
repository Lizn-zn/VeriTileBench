import bench.support.FP.Lemmas.RotaryPair.RoundedOnes
import bench.bug_detection.tasks.rope_interleaved.IO
import bench.bug_detection.tasks.rope_interleaved.FPEquiv

/-! `rope_interleaved` is inequivalent under the rule table. The counterexample is the
all-ones input in the backend that never rounds: in row 1, column 1 the original pairs with column 65 and stores `cos θ - sin θ < 1` for a small positive angle, while the candidate pairs with column 0 at angle 1 and stores `cos 1 + sin 1 > 1`. -/
namespace VeriTile.Bench.BugDetection.rope_interleaved.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact
open VeriTile.Triton.FP.RotaryPair VeriTile.Triton.FP.RotaryPair.Ones
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem original_source : Kernels.original = source .reference 256 16 := by rfl
theorem candidate_source : Kernels.candidate = source .interleaved 256 16 := by rfl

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
def right : State Ext := (Generic.execution back .interleaved 256 16 ones).val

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
  rw [candidate_source]; exact (Generic.execution back .interleaved 256 16 ones).property

/-- The two exact outputs at row 1, column 1 differ. -/
theorem values_ne : value .reference 16 1 1 ≠ value .interleaved 16 1 1 := by
  have c := cos_add_sin_one
  have pos : (0:ℝ) < (10000.0:ℝ) ^ (-2.0 * (1:ℝ) / 128.0) := Real.rpow_pos_of_pos (by norm_num) _
  have le : (10000.0:ℝ) ^ (-2.0 * (1:ℝ) / 128.0) ≤ 1 :=
    Real.rpow_le_one_of_one_le_of_nonpos (by norm_num) (by norm_num)
  have d := cos_sub_sin_lt pos le
  simp [value, theta, sign, activeWidth, rotateFirst, direction, channel, denominator]
  linarith

def spot : TileIndex [32768] := (⟨129, by decide⟩, PUnit.unit)

theorem left_cell : left.mem "out" 129 = Cell.mk .bf16 (Ext.fin (value .reference 16 1 1)) := by
  unfold left
  exact cell_at .reference 256 16 ⟨1, by decide⟩ ⟨1, by decide⟩ _ rfl

theorem right_cell : right.mem "out" 129 = Cell.mk .bf16 (Ext.fin (value .interleaved 16 1 1)) := by
  unfold right
  exact cell_at .interleaved 256 16 ⟨1, by decide⟩ ⟨1, by decide⟩ _ rfl

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 129 = Cell.mk .bf16 (Ext.fin (value .reference 16 1 1)))
    (hr : b.mem "out" 129 = Cell.mk .bf16 (Ext.fin (value .interleaved 16 1 1))) :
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
end VeriTile.Bench.BugDetection.rope_interleaved.Rounded
