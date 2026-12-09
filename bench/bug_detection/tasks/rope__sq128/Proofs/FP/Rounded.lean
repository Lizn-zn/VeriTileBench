import bench.support.FP.Lemmas.RotaryPair.RoundedWidened
import bench.support.FP.Lemmas.RotaryAngle.RoundedNearest
import bench.bug_detection.tasks.rope__sq128.IO
import bench.bug_detection.tasks.rope__sq128.FPEquiv

/-! `rope__sq128` is inequivalent under the rule table. The counterexample keeps fp32
arithmetic exact and rounds everything else to nearest. The input is `225/512`
in row 11, column 0, `-1` in column 64 of that row, and zero elsewhere. The
angle of that cell is exactly `11`, just past `7π/2`, where the cosine is
`≈ 0.0044` and the sine `≈ -0.99999`. The original rounds both to bf16
(`145/32768` and `-1`) and rounds every product and sum, storing `-1`. The
candidate keeps them in fp32, sums exactly to `≈ -0.998045` and rounds once,
storing `-255/256`. See `RotaryPair.Widened`. -/
namespace VeriTile.Bench.BugDetection.rope__sq128.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.RotaryPair.Nearest (pair_out)
open VeriTile.Triton.FP.RotaryPair.Widened (wit reference_value widened_value)
open VeriTile.Triton.FP.RotaryPair (source)
open VeriTile.Triton.FP
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem original_source : Kernels.original = source .reference 2048 128 := by rfl
theorem candidate_source : Kernels.candidate = source .widened 2048 128 := by rfl

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (fun i => Fin.elim0 i)
  exact fun idx => Ext.fin (if idx.1.val = 1408 then 225 / 512 else if idx.1.val = 1472 then -1 else 0)

abbrev start : State Ext := wit

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 262144 else 0

theorem q_bound : bounds "q" = 262144 := by simp [bounds, IO.FP.io, IO.core]
theorem out_bound : bounds "out" = 262144 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    change TileIndex [262144] at j
    change TileShape.linearIndex [262144] j < bounds "q"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,q_bound] using j.1.isLt
  · intro o j _
    fin_cases o
    change TileIndex [262144] at j
    change TileShape.linearIndex [262144] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,out_bound] using j.1.isLt
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  change TileIndex [262144] at j
  refine ⟨if j.1.val = 1408 then 225 / 512 else if j.1.val = 1472 then -1 else 0, rfl, ?_⟩
  split_ifs <;> norm_num [standardBound]

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  change TileIndex [262144] at j
  change wit.mem "q" (TileShape.linearIndex [262144] j) =
    Cell.mk .bf16 (Ext.fin (if j.1.val = 1408 then 225 / 512 else if j.1.val = 1472 then -1 else 0))
  simp only [wit, TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]

def left : State Ext := (RotaryPair.Generic.execution back .reference 2048 128 start).val
def right : State Ext := (RotaryPair.Generic.execution back .widened 2048 128 start).val

theorem safe_left : ScheduleSafe bounds [job Kernels.original N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
  rw [original_source]
  exact RotaryPair.Generic.safe back _ 2048 128 bounds (by rw [q_bound]) (by rw [out_bound]) start

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
  rw [candidate_source]
  exact RotaryPair.Generic.safe back _ 2048 128 bounds (by rw [q_bound]) (by rw [out_bound]) start

theorem run_left : runSchedule [job Kernels.original N plans] start = some left := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody start = some left
  rw [original_source]; exact (RotaryPair.Generic.execution back .reference 2048 128 start).property

theorem run_right : runSchedule [job Kernels.candidate N plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]; exact (RotaryPair.Generic.execution back .widened 2048 128 start).property

def spot : TileIndex [262144] := (⟨1408, by decide⟩, PUnit.unit)

theorem left_cell : left.mem "out" 1408 = Cell.mk .bf16 (Ext.fin (-1)) := by
  unfold left
  rw [pair_out .reference 2048 128 start ⟨11, by decide⟩ ⟨0, by decide⟩ 1408 (by decide)]
  exact congrArg _ (reference_value 128 (by decide))

theorem right_cell : right.mem "out" 1408 = Cell.mk .bf16 (Ext.fin (-(255 / 256))) := by
  unfold right
  rw [pair_out .widened 2048 128 start ⟨11, by decide⟩ ⟨0, by decide⟩ 1408 (by decide)]
  exact congrArg _ (widened_value 128 (by decide))

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 1408 = Cell.mk .bf16 (Ext.fin (-1)))
    (hr : b.mem "out" 1408 = Cell.mk .bf16 (Ext.fin (-(255 / 256)))) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 1408) ≠ mapCell id (b.mem "out" 1408)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  norm_num at values

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, spot, trivial, observed_ne left right left_cell right_cell⟩

#axiomsClean inequivalent
end
end VeriTile.Bench.BugDetection.rope__sq128.Rounded
