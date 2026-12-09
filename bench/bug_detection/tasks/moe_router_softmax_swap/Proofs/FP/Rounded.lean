import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtWitness
import bench.support.FP.Lemmas.MoETopKRenorm.Rounded
import bench.support.FP.Lemmas.MoETopKRenorm.Rounded
import bench.bug_detection.tasks.moe_router_softmax_swap.FPEquiv

/-! `moe_router_softmax_swap` is inequivalent under the rule table. The
counterexample runs in the backend that never rounds, on the sample input of
`moe_topk_renorm_skipped`. The router is zero, so every logit is `0`: the
original's sigmoid score is `1/2` for each expert, the candidate's softmax
score is `1/128`. Both select experts 0 to 5, but the routing weight
`s / (6s + ε) · 2.826` differs, and with it output cell 0. -/
namespace VeriTile.Bench.BugDetection.moe_router_softmax_swap.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt (outWord uniformReal uniform_weight_difference)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem outputs_differ : uniformReal Bool.false * unit ≠ uniformReal Bool.true * unit := by
  intro h
  exact uniform_weight_difference (mul_right_cancel₀ unit_pos.ne' h)

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (outWord Bool.false))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (outWord Bool.true)) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read, outWord] at values
  injection values with values
  exact outputs_differ values

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨safeLeft, safeRight, left, right, runLeft, runRight, cellLeft, cellRight⟩ :=
    VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt.executions back
  exact ⟨exact, exact_admitsTable, plans, vals, trivial,
    VeriTile.Triton.FP.MoETopKRenorm.OnExt.standard_inputs, bounds, witnessState,
    left, right, bounded, witness_typed, safeLeft, safeRight, runLeft, runRight,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right cellLeft cellRight⟩

end
end VeriTile.Bench.BugDetection.moe_router_softmax_swap.Rounded
