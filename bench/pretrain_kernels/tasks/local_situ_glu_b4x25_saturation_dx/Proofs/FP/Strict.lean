import bench.pretrain_kernels.tasks.local_situ_glu_b4x25_saturation_dx.Contract
import bench.support.FP.Lemmas.SiTU.Backward4x25
import bench.support.FP.SingleLaunch

namespace VeriTile.Bench.PretrainKernels.local_situ_glu_b4x25_saturation_dx.Strict
open VeriTile Triton
open VeriTile.Bench.SingleLaunch
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 2000000
open FP.Structural
open scoped VeriTile.Spec

namespace ScratchProof
/-- The entire original body, retaining every cast, index and operation. -/
theorem original_instance : Kernels.original = FP.SiTUAsymmetricBackward.source Bool.false := by rfl

/-- The entire candidate body with its actual scratch regions. -/
theorem candidate_instance : Kernels.candidate = FP.SiTUAsymmetricBackward.source Bool.true := by rfl

/-- All public input, output and scratch channels are unchanged. -/
theorem public_io (α : Type) : IO.FP.io α = FP.SiTUAsymmetricBackward.io α := by rfl
end ScratchProof

/-- On every backend and for every input set, the two launches store the same
output cells and leave the same exterior. -/
theorem agree {α : Type} [Inhabited α] (M : Algebra α)
    (Allowed : (IO.FP.io α).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (io := IO.FP.io α) Kernels.original M fun vals => IO.FP.admissible vals ∧ Allowed vals)
      (single (io := IO.FP.io α) Kernels.candidate M fun vals => IO.FP.admissible vals ∧ Allowed vals) := by
  exact FP.SiTUAsymmetricBackward.equivalent M (fun vals => IO.FP.admissible vals ∧ Allowed vals)

#axiomsClean ScratchProof.original_instance
#axiomsClean ScratchProof.candidate_instance
#axiomsClean ScratchProof.public_io
#axiomsClean agree

end
end VeriTile.Bench.PretrainKernels.local_situ_glu_b4x25_saturation_dx.Strict
