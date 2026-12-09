import bench.support.FP.Lemmas.MoETopKRenorm.ExtSourceGraph
import bench.bug_detection.tasks.moe_topk_renorm_skipped.FPEquiv
import bench.support.FP.Lemmas.MoETopKRenorm.Rounded
set_option autoImplicit false
/-! `moe_topk_renorm_skipped` is inequivalent under the rule table. The
counterexample runs in the backend that never rounds. The router is zero, so
every routing score is `1/2` and each token selects experts 0 to 5. Only
expert 0 has nonzero weights, and its output in column 0 is `unit = silu(1)`.
The original scales it by the renormalised weight `1/2 / (3 + ε) · 2.826`,
the candidate by the raw `1/2 · 2.826`. -/
namespace VeriTile.Bench.BugDetection.moe_topk_renorm_skipped.Rounded
open VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact
open VeriTile.Triton.FP.MoETopKRenorm (source program)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact bounded_x _
  · exact bounded_zero
  · exact bounded_single _
  · exact bounded_single _
  · exact bounded_single _
  · exact bounded_zero
  · exact bounded_zero
  · exact bounded_zero

theorem outputs_differ : weightReal Bool.false * unit ≠ weightReal Bool.true * unit := by
  intro h
  exact weights_differ (mul_right_cancel₀ unit_pos.ne' h)

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (out16 Bool.false))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (out16 Bool.true)) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read, out16] at values
  injection values with values
  exact outputs_differ values

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨safeLeft, safeRight, left, right, runLeft, runRight, cellLeft, cellRight⟩ := executions back
  exact ⟨exact, exact_admitsTable, plans, vals, trivial, standard_inputs, bounds, witnessState, left, right,
    bounded, witness_typed, safeLeft, safeRight, runLeft, runRight,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right cellLeft cellRight⟩

end
end VeriTile.Bench.BugDetection.moe_topk_renorm_skipped.Rounded

