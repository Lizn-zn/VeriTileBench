import bench.bug_detection.tasks.moe_topk_renorm_skipped.Correct
import bench.bug_detection.tasks.moe_topk_renorm_skipped.FPEquiv
import bench.bug_detection.tasks.moe_topk_renorm_skipped.Proofs.FPEquiv

namespace VeriTile.Bench.BugDetection.moe_topk_renorm_skipped
open VeriTile Triton
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 2000000
open scoped VeriTile.Triton.LogicalScheduledKernelIO

example : correctnessProblem = Spec.Real (IO.realIO ⊨ Contract.output) := rfl
example : IO.core.nIn = 8 := rfl
example : IO.core.oarity (0 : Fin 1) = 32768 := rfl
example : IO.inputs.symm ∘ IO.inputs = id := Equiv.symm_comp_self _
/-- The headline proves the catalog goal `inequivalenceProblem`. -/
example (R : Rules) : inequivalenceProblem R := inequivalence R
end
end VeriTile.Bench.BugDetection.moe_topk_renorm_skipped
