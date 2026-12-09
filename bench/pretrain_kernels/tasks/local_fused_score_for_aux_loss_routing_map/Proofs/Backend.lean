import bench.pretrain_kernels.tasks.local_fused_score_for_aux_loss_routing_map.FPEquiv
import bench.support.FP.SingleLaunch

namespace VeriTile.Bench.PretrainKernels.local_fused_score_for_aux_loss_routing_map
open VeriTile Triton
noncomputable section
open FP.Structural
open VeriTile.Bench.SingleLaunch

/-- Unsolved connection from the original's public launches to a supplied
native source schedule, on the backend `M`, in every order the launches may
run. The native implementation must use actual source invocations. This goal
carries execution, safety, typed outputs and the exterior frame. -/
def originalBackendBindingProblem (M : Algebra RoundedExt.Ext)
    (Allowed : (IO.FP.io RoundedExt.Ext).Inputs → Prop)
    (native : ProgramIO.Implementation (IO.FP.io RoundedExt.Ext)
      (fun vals => IO.FP.admissible vals ∧ Allowed vals) .exactCells) : Prop :=
  original.BackendBinding M Allowed native

/-- The same connection for the candidate's public launches. -/
def candidateBackendBindingProblem (M : Algebra RoundedExt.Ext)
    (Allowed : (IO.FP.io RoundedExt.Ext).Inputs → Prop)
    (native : ProgramIO.Implementation (IO.FP.io RoundedExt.Ext)
      (fun vals => IO.FP.admissible vals ∧ Allowed vals) .exactCells) : Prop :=
  candidate.BackendBinding M Allowed native

/-- Additional finite-domain connection required by the Real specialization. -/
def originalRealProjectionProblem {α : Type} [Inhabited α] (M : Algebra α)
    (Allowed : (IO.FP.io α).Inputs → Prop) : Prop :=
  ProgramIO.Implementation.Equivalent
    (single (io := IO.FP.io α) Kernels.original M fun vals => IO.FP.admissible vals ∧ Allowed vals)
    (single (io := IO.FP.io α) Kernels.realOriginal M fun vals => IO.FP.admissible vals ∧ Allowed vals)

end
end VeriTile.Bench.PretrainKernels.local_fused_score_for_aux_loss_routing_map
