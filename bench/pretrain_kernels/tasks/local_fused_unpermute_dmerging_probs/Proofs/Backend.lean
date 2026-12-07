import bench.pretrain_kernels.tasks.local_fused_unpermute_dmerging_probs.FPEquiv

namespace VeriTile.Bench.PretrainKernels.local_fused_unpermute_dmerging_probs
open VeriTile Triton
noncomputable section
open FP.Structural

/-- Unsolved connection from the original's public launches to a supplied
native source schedule, on the backend `M`, in every order the launches may
run. The native implementation must use actual source invocations. This goal
carries execution, safety, typed outputs and the exterior frame. -/
def originalBackendBindingProblem (M : Algebra RoundedExt.Ext)
    (Allowed : (IO.FP.io RoundedExt.Ext).Inputs → Prop)
    (native : ProgramIO.Implementation (IO.FP.io RoundedExt.Ext)
      (fun vals => (IO.FP.admissible vals ∧ IO.FP.metadataAdmissible RoundedKernelPair.decode vals) ∧
        Allowed vals) .exactCells) : Prop :=
  original.BackendBinding M Allowed native

/-- The same connection for the candidate's public launches. -/
def candidateBackendBindingProblem (M : Algebra RoundedExt.Ext)
    (Allowed : (IO.FP.io RoundedExt.Ext).Inputs → Prop)
    (native : ProgramIO.Implementation (IO.FP.io RoundedExt.Ext)
      (fun vals => (IO.FP.admissible vals ∧ IO.FP.metadataAdmissible RoundedKernelPair.decode vals) ∧
        Allowed vals) .exactCells) : Prop :=
  candidate.BackendBinding M Allowed native

end
end VeriTile.Bench.PretrainKernels.local_fused_unpermute_dmerging_probs
