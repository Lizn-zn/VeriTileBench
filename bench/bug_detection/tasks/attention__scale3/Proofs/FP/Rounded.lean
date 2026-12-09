import bench.support.FP.Lemmas.FiniteMaskAttention.RoundedFill
import bench.bug_detection.tasks.attention__scale3.IO
import bench.bug_detection.tasks.attention__scale3.FPEquiv
import bench.support.FP.Lemmas.Numerics.Constants

/-! `attention__scale3` is inequivalent under the rule table. The counterexample keeps fp32
arithmetic exact and rounds everything else to nearest. Query element 0 is
`512`, key element 0 is `-512`, value element 0 is `1`, everything else is
zero. Output row 0 of head 0 sees one key, scored `-23168`. The original
masks the other keys with a huge negative score and stores the value `1`.
The candidate fills masked scores with `-10000` (bf16 `-9984`), which beats
`-23168`, so all weight goes to the masked keys and it stores `0`. -/
namespace VeriTile.Bench.BugDetection.attention__scale3.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.FiniteMaskAttention.OnExt
open VeriTile.Triton.FP.FiniteMaskAttention.FillWitness
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (dot_ok)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

def word (v : ℝ) (j : TileIndex [n]) : Ext := Ext.fin (if j.1.val = 0 then v else 0)

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i)))
  · exact word 512
  · exact word (-512)
  · exact word 1

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 16*64*128 else 0

theorem q_bound : bounds "q" = 16*64*128 := by simp [bounds, IO.FP.io, IO.core]
theorem k_bound : bounds "k" = 16*64*128 := by simp [bounds, IO.FP.io, IO.core]
theorem v_bound : bounds "v" = 16*64*128 := by simp [bounds, IO.FP.io, IO.core]
theorem o_bound : bounds "out" = 16*64*128 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [16*64*128] at j
      change TileShape.linearIndex [16*64*128] j < bounds "q"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,q_bound] using j.1.isLt
    · change TileIndex [8*64*128] at j
      change TileShape.linearIndex [8*64*128] j < bounds "k"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,k_bound]
      exact Nat.lt_trans j.1.isLt (by decide)
    · change TileIndex [8*64*128] at j
      change TileShape.linearIndex [8*64*128] j < bounds "v"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,v_bound]
      exact Nat.lt_trans j.1.isLt (by decide)
  · intro o j _
    fin_cases o
    change TileIndex [64*16*128] at j
    change TileShape.linearIndex [64*16*128] j < bounds "out"
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,o_bound]
    exact Nat.lt_of_lt_of_le j.1.isLt (by decide)
  · intro s
    exact Fin.elim0 s

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact ⟨_, rfl, by split_ifs <;> norm_num [standardBound]⟩
  · exact ⟨_, rfl, by split_ifs <;> norm_num [standardBound]⟩
  · exact ⟨_, rfl, by split_ifs <;> norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  · change TileIndex [16*64*128] at j
    change start.mem "q" (TileShape.linearIndex [16*64*128] j) = Cell.mk .bf16 (word 512 j)
    rw [show TileShape.linearIndex [16*64*128] j = j.1.val by simp [TileShape.linearIndex, TileShape.product]]
    rfl
  · change TileIndex [8*64*128] at j
    change start.mem "k" (TileShape.linearIndex [8*64*128] j) = Cell.mk .bf16 (word (-512) j)
    rw [show TileShape.linearIndex [8*64*128] j = j.1.val by simp [TileShape.linearIndex, TileShape.product]]
    rfl
  · change TileIndex [8*64*128] at j
    change start.mem "v" (TileShape.linearIndex [8*64*128] j) = Cell.mk .bf16 (word 1 j)
    rw [show TileShape.linearIndex [8*64*128] j = j.1.val by simp [TileShape.linearIndex, TileShape.product]]
    rfl

theorem original_source : Kernels.original = source Bool.false (15+1) (62+2) 128 := by rfl
theorem candidate_source : Kernels.candidate = source Bool.true (15+1) (62+2) 128 := by rfl

alias seqPos := VeriTile.Bench.Lemmas.Numerics.pos_62_add_2

local notation "leftS" => Subtype.val (execution back dot dot_ok Bool.false (15+1) (62+2) 128 seqPos start)
local notation "rightS" => Subtype.val (execution back dot dot_ok Bool.true (15+1) (62+2) 128 seqPos start)

theorem left_cell : (leftS).mem "out" 0 = Cell.mk .bf16 (Ext.fin 1) :=
  original_cell 62 seqPos

theorem right_cell : (rightS).mem "out" 0 = Cell.mk .bf16 (Ext.fin 0) :=
  candidate_cell 62 seqPos

theorem safe_left : ScheduleSafe bounds [job Kernels.original N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
  rw [original_source]
  exact source_safe back dot dot_ok Bool.false (62+2) (by decide) bounds
    (by rw [q_bound]; all_goals omega) (by rw [k_bound]; all_goals omega) (by rw [v_bound]; all_goals omega) (by rw [o_bound]; all_goals omega) start

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
  rw [candidate_source]
  exact source_safe back dot dot_ok Bool.true (62+2) (by decide) bounds
    (by rw [q_bound]; all_goals omega) (by rw [k_bound]; all_goals omega) (by rw [v_bound]; all_goals omega) (by rw [o_bound]; all_goals omega) start

theorem run_left : runSchedule [job Kernels.original N plans] start = some leftS := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody start = some leftS
  rw [original_source]
  exact (execution back dot dot_ok Bool.false (15+1) (62+2) 128 seqPos start).property

theorem run_right : runSchedule [job Kernels.candidate N plans] start = some rightS := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some rightS
  rw [candidate_source]
  exact (execution back dot dot_ok Bool.true (15+1) (62+2) 128 seqPos start).property

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin 0)) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  norm_num at values

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, leftS, rightS,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne leftS rightS left_cell right_cell⟩

#axiomsClean inequivalent
end
end VeriTile.Bench.BugDetection.attention__scale3.Rounded
