import bench.pretrain_kernels.tasks.local_fused_probs_scale_dx.Contract

import bench.support.FP.DenseScale
import bench.support.FP.SingleLaunch
import bench.support.FP.Lemmas.MoEAuxGradient.Normalized

namespace VeriTile.Bench.PretrainKernels.local_fused_probs_scale_dx.Strict
open VeriTile Triton
open VeriTile.Bench.SingleLaunch
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 2000000
open FP.Structural
open scoped VeriTile.Spec

namespace ScratchProof
alias normalized := VeriTile.Bench.Lemmas.MoEAuxGradient.normalized_4096_2048_8388608

theorem original_instance : Kernels.original =
    FP.DenseScale.source "input1" "input0" "vto_copy_2" "vmul_1" "vto_copy_3" "out" 4096 2048 8388608 := by rfl

theorem candidate_instance : Kernels.candidate =
    FP.DenseScale.source "input1" "input0" "candidate_vto_copy_2" "candidate_vmul_1" "candidate_vto_copy_3" "out" 4096 2048 8388608 := by rfl

theorem public_io (α : Type) : IO.FP.io α =
    FP.DenseScale.io α Bool.true 4096 8388608 "input1" "input0" "vto_copy_2" "vmul_1" "vto_copy_3" "candidate_vto_copy_2" "candidate_vmul_1" "candidate_vto_copy_3" "out" := by rfl
end ScratchProof

/-- On every backend and for every input set, the two launches store the same
output cells and leave the same exterior. -/
theorem agree {α : Type} [Inhabited α] (M : Algebra α)
    (Allowed : (IO.FP.io α).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (io := IO.FP.io α) Kernels.original M fun vals => IO.FP.admissible vals ∧ Allowed vals)
      (single (io := IO.FP.io α) Kernels.candidate M fun vals => IO.FP.admissible vals ∧ Allowed vals) := by
  exact FP.DenseScale.equivalent M Bool.true 4096 2048 8388608 (by decide) ScratchProof.normalized
    "input1" "input0" "vto_copy_2" "vmul_1" "vto_copy_3" "candidate_vto_copy_2" "candidate_vmul_1" "candidate_vto_copy_3" "out" (by decide) (by decide)
    (fun vals => IO.FP.admissible vals ∧ Allowed vals)

#axiomsClean ScratchProof.normalized
#axiomsClean ScratchProof.original_instance
#axiomsClean ScratchProof.candidate_instance
#axiomsClean ScratchProof.public_io
#axiomsClean agree

end
end VeriTile.Bench.PretrainKernels.local_fused_probs_scale_dx.Strict
