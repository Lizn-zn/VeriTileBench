import bench.pretrain_kernels.tasks.local_expert_bias_update_zero_mean.Contract
import bench.pretrain_kernels.tasks.local_expert_bias_update_zero_mean.Proofs.FP.Graph
import bench.support.FP.SingleLaunch

namespace VeriTile.Bench.PretrainKernels.local_expert_bias_update_zero_mean.Strict
open VeriTile Triton
open VeriTile.Bench.SingleLaunch
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 2000000
open FP.Structural
open scoped VeriTile.Spec

namespace ScratchProof
/-- The complete, unchanged original source, including casts and reductions. -/
theorem original_instance : Kernels.original = FP.ExpertBiasUpdateZeroMean.source Bool.false := by rfl

/-- The complete, unchanged candidate source with its actual scratch regions. -/
theorem candidate_instance : Kernels.candidate = FP.ExpertBiasUpdateZeroMean.source Bool.true := by rfl

/-- All input/output/scratch cells and windows use the original public IO. -/
theorem public_io (α : Type) : IO.FP.io α = FP.ExpertBiasUpdateZeroMean.io α := by rfl
end ScratchProof

/-- On every backend and for every input set, the two launches store the same
output cells and leave the same exterior. -/
theorem agree {α : Type} [Inhabited α] (M : Algebra α)
    (lt : α → α → Bool) (hlt : M.compareLt none .real = some lt)
    (Allowed : (IO.FP.io α).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (io := IO.FP.io α) Kernels.original M fun vals => IO.FP.admissible vals ∧ Allowed vals)
      (single (io := IO.FP.io α) Kernels.candidate M fun vals => IO.FP.admissible vals ∧ Allowed vals) := by
  exact FP.ExpertBiasUpdateZeroMean.equivalent M lt hlt (fun vals => IO.FP.admissible vals ∧ Allowed vals)

#axiomsClean ScratchProof.original_instance
#axiomsClean ScratchProof.candidate_instance
#axiomsClean ScratchProof.public_io
#axiomsClean agree

end
end VeriTile.Bench.PretrainKernels.local_expert_bias_update_zero_mean.Strict
