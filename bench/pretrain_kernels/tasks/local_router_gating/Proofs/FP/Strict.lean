import bench.pretrain_kernels.tasks.local_router_gating.Contract
import bench.pretrain_kernels.tasks.local_router_gating.Proofs.FP.Graph
import bench.support.FP.SingleLaunch

namespace VeriTile.Bench.PretrainKernels.local_router_gating.Strict
open VeriTile Triton
open VeriTile.Bench.SingleLaunch
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 2000000
open FP.Structural
open scoped VeriTile.Spec

namespace SourceProof
/-- The complete source, with all casts, branches and index expressions. -/
theorem original_instance : Kernels.original = FP.RouterGating.source Bool.false := by rfl

theorem candidate_instance : Kernels.candidate = FP.RouterGating.source Bool.true := by rfl

/-- All public typed windows, including every scratch buffer. -/
theorem public_io (α : Type) : IO.FP.io α = FP.RouterGating.io α := by rfl
end SourceProof

/-- On every backend and for every input set, the two launches store the same
output cells and leave the same exterior. -/
theorem agree {α : Type} [Inhabited α] (M : Algebra α)
    (dot3 : FP.RouterGating.DotFn3 α 256) (hdot3 : FP.RouterGating.DotSupported3 M 256 dot3)
    (Allowed : (IO.FP.io α).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (io := IO.FP.io α) Kernels.original M fun vals => IO.FP.admissible vals ∧ Allowed vals)
      (single (io := IO.FP.io α) Kernels.candidate M fun vals => IO.FP.admissible vals ∧ Allowed vals) := by
  exact FP.RouterGating.equivalent M dot3 hdot3 (fun vals => IO.FP.admissible vals ∧ Allowed vals)

#axiomsClean SourceProof.original_instance
#axiomsClean SourceProof.candidate_instance
#axiomsClean SourceProof.public_io
#axiomsClean agree

end
end VeriTile.Bench.PretrainKernels.local_router_gating.Strict
