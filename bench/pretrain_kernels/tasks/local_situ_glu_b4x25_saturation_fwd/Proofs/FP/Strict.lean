import bench.pretrain_kernels.tasks.local_situ_glu_b4x25_saturation_fwd.Contract
import bench.support.FP.Lemmas.SiTU.Forward4x25
import bench.support.FP.SingleLaunch

namespace VeriTile.Bench.PretrainKernels.local_situ_glu_b4x25_saturation_fwd.Strict
open VeriTile Triton
open VeriTile.Bench.SingleLaunch
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 2000000
open FP.Structural
open scoped VeriTile.Spec

namespace ScratchProof
/-- The complete original body, including its casts and integer addresses. -/
theorem original_instance : Kernels.original = FP.SiTUForward4x25.source Bool.false 1572864 := by rfl

/-- The complete candidate body; only its scratch regions differ. -/
theorem candidate_instance : Kernels.candidate = FP.SiTUForward4x25.source Bool.true 1572864 := by rfl

/-- Every input, output and scratch channel uses the unchanged public IO. -/
theorem public_io (α : Type) : IO.FP.io α = FP.SiTUForward4x25.io α 1572864 := by rfl
end ScratchProof

/-- On every backend and for every input set, the two launches store the same
output cells and leave the same exterior. -/
theorem agree {α : Type} [Inhabited α] (M : Algebra α)
    (Allowed : (IO.FP.io α).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (io := IO.FP.io α) Kernels.original M fun vals => IO.FP.admissible vals ∧ Allowed vals)
      (single (io := IO.FP.io α) Kernels.candidate M fun vals => IO.FP.admissible vals ∧ Allowed vals) := by
  exact FP.SiTUForward4x25.equivalent M 1572864 (by decide)
    (fun vals => IO.FP.admissible vals ∧ Allowed vals)

#axiomsClean ScratchProof.original_instance
#axiomsClean ScratchProof.candidate_instance
#axiomsClean ScratchProof.public_io
#axiomsClean agree

end
end VeriTile.Bench.PretrainKernels.local_situ_glu_b4x25_saturation_fwd.Strict
