import bench.pretrain_kernels.tasks.local_deepgemm_grouped_fwd.Contract
import bench.pretrain_kernels.tasks.local_deepgemm_grouped_fwd.Proofs.FP.Graph
import bench.support.FP.SingleLaunch

namespace VeriTile.Bench.PretrainKernels.local_deepgemm_grouped_fwd.Strict
open VeriTile Triton
open VeriTile.Bench.SingleLaunch
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 2000000
open FP.Structural
open scoped VeriTile.Spec

namespace SourceProof
/-- The complete source, with all casts, branches and index expressions. -/
theorem original_instance : Kernels.original = FP.DeepGemmGroupedForward.source Bool.false := by rfl

theorem candidate_instance : Kernels.candidate = FP.DeepGemmGroupedForward.source Bool.true := by rfl

/-- All public typed windows, including every scratch buffer. -/
theorem public_io (α : Type) : IO.FP.io α = FP.DeepGemmGroupedForward.io α := by rfl
end SourceProof

/-- On every backend and for every input set, the two launches store the same
output cells and leave the same exterior. -/
theorem agree {α : Type} [Inhabited α] (M : Algebra α)
    (dot1 : FP.DeepGemmGroupedForward.DotFn1 α 128) (hdot1 : FP.DeepGemmGroupedForward.DotSupported1 M 128 dot1)
    (dot2 : FP.DeepGemmGroupedForward.DotFn2 α 128) (hdot2 : FP.DeepGemmGroupedForward.DotSupported2 M 128 dot2)
    (Allowed : (IO.FP.io α).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (io := IO.FP.io α) Kernels.original M fun vals => IO.FP.admissible vals ∧ Allowed vals)
      (single (io := IO.FP.io α) Kernels.candidate M fun vals => IO.FP.admissible vals ∧ Allowed vals) := by
  exact FP.DeepGemmGroupedForward.equivalent M dot1 hdot1 dot2 hdot2 (fun vals => IO.FP.admissible vals ∧ Allowed vals)

#axiomsClean SourceProof.original_instance
#axiomsClean SourceProof.candidate_instance
#axiomsClean SourceProof.public_io
#axiomsClean agree

end
end VeriTile.Bench.PretrainKernels.local_deepgemm_grouped_fwd.Strict
