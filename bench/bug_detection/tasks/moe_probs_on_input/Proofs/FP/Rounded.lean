import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtSourceGraph
import bench.support.FP.Lemmas.MoETopKRenorm.Rounded
import bench.support.FP.Lemmas.MoETopKRenorm.Rounded
import bench.bug_detection.tasks.moe_probs_on_input.FPEquiv

/-! `moe_probs_on_input` is inequivalent under the rule table. The
counterexample runs in the backend that never rounds, on the sample input of
`moe_topk_renorm_skipped`: the router is zero, every token selects experts 0 to
5 with weight `w = 1/2 / (3 + ε) · 2.826`, and only expert 0 has nonzero
weights. The original stores `w · silu(1)` in output cell 0. The candidate
scales the expert input instead, so the weight passes through the activation
and it stores `w · logistic(w) · w`. -/
namespace VeriTile.Bench.BugDetection.moe_probs_on_input.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt (candidateReal different invocation)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (out16 Bool.false))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin candidateReal)) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read, out16] at values
  injection values with values
  exact different values

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨safeLeft, safeRight, left, right, runLeft, runRight, cellLeft, cellRight⟩ :=
    VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt.executions back
  exact ⟨exact, exact_admitsTable, plans, vals, trivial,
    VeriTile.Triton.FP.MoETopKRenorm.OnExt.standard_inputs, bounds, witnessState,
    left, right, bounded, witness_typed, safeLeft, safeRight, runLeft, runRight,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right cellLeft cellRight⟩

end
end VeriTile.Bench.BugDetection.moe_probs_on_input.Rounded
