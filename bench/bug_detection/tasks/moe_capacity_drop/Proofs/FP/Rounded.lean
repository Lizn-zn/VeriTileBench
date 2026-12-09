import bench.bug_detection.tasks.moe_capacity_drop.Proofs.FP.ExtSourceGraph
import bench.support.FP.Lemmas.MoETopKRenorm.Rounded
import bench.support.FP.Lemmas.MoETopKRenorm.Rounded
import bench.bug_detection.tasks.moe_capacity_drop.FPEquiv

/-! `moe_capacity_drop` is inequivalent under the rule table. The
counterexample runs in the backend that never rounds, on the sample input of
`moe_topk_renorm_skipped`: every token selects experts 0 to 5 and only expert 0
has nonzero weights. The original stores `w · silu(1)` in column 0 of every
token row. The candidate allows each expert one use, so token 1 finds expert 0
already taken and its row keeps `0`. -/
namespace VeriTile.Bench.BugDetection.moe_capacity_drop.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem output_ne : weightReal Bool.false * unit ≠ 0 :=
  (mul_pos VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt.selected_pos unit_pos).ne'

def spot : TileIndex [32768] := (⟨2048, by decide⟩, PUnit.unit)

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 2048 = Cell.mk .bf16 (out16 Bool.false))
    (hr : b.mem "out" 2048 = Cell.mk .bf16 (Ext.fin 0)) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 2048) ≠ mapCell id (b.mem "out" 2048)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read, out16] at values
  injection values with values
  exact output_ne values

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨safeLeft, safeRight, left, right, runLeft, runRight, cellLeft, cellRight⟩ :=
    VeriTile.Triton.FP.MoECapacityDrop.OnExt.witness_runs back
  exact ⟨exact, exact_admitsTable, plans, vals, trivial,
    VeriTile.Triton.FP.MoETopKRenorm.OnExt.standard_inputs, bounds, witnessState,
    left, right, bounded, witness_typed, safeLeft, safeRight, runLeft, runRight,
    ⟨0, by decide⟩, spot, trivial, observed_ne left right cellLeft cellRight⟩

end
end VeriTile.Bench.BugDetection.moe_capacity_drop.Rounded
