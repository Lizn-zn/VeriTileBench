import bench.pretrain_kernels.tasks.local_fused_hc_post_bda_dres.Contract
import bench.support.FP.DenseRoundtrip
import bench.support.FP.SingleLaunch

namespace VeriTile.Bench.PretrainKernels.local_fused_hc_post_bda_dres.Strict
open VeriTile Triton
open VeriTile.Bench.SingleLaunch
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 2000000
open FP.Structural
open scoped VeriTile.Spec

namespace ScratchProof
/-- The unchanged row-major index calculation in both actual kernels. -/
def layout : FP.DenseRoundtrip.Layout := ⟨33554432,2,8192,4096,2048,4,2048⟩

theorem normalized : FP.DenseRoundtrip.Normalized 67108864 layout := by
  intro i
  dsimp [layout, FP.DenseRoundtrip.Layout.index]
  have hi := i.isLt
  omega

/-- Full source-instance equalities retain every load, cast, index and store. -/
theorem original_instance : Kernels.original =
    FP.DenseRoundtrip.source "input0" "vto_copy_5" "vto_copy_6" "out" 67108864 layout := by rfl

theorem candidate_instance : Kernels.candidate =
    FP.DenseRoundtrip.source "input0" "candidate_vto_copy_5" "candidate_vto_copy_6" "out" 67108864 layout := by rfl

theorem public_io (α : Type) : IO.FP.io α =
    FP.DenseRoundtrip.io α 67108864 "input0" "vto_copy_5" "vto_copy_6"
      "candidate_vto_copy_5" "candidate_vto_copy_6" "out" := by rfl
end ScratchProof

/-- On every backend and for every input set, the two launches store the same
output cells and leave the same exterior. -/
theorem agree {α : Type} [Inhabited α] (M : Algebra α)
    (Allowed : (IO.FP.io α).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (io := IO.FP.io α) Kernels.original M fun vals => IO.FP.admissible vals ∧ Allowed vals)
      (single (io := IO.FP.io α) Kernels.candidate M fun vals => IO.FP.admissible vals ∧ Allowed vals) := by
  exact FP.DenseRoundtrip.equivalent M 67108864 ScratchProof.layout ScratchProof.normalized
    "input0" "vto_copy_5" "vto_copy_6" "candidate_vto_copy_5" "candidate_vto_copy_6" "out"
    (fun vals => IO.FP.admissible vals ∧ Allowed vals)

#axiomsClean ScratchProof.normalized
#axiomsClean ScratchProof.original_instance
#axiomsClean ScratchProof.candidate_instance
#axiomsClean ScratchProof.public_io
#axiomsClean agree

end
end VeriTile.Bench.PretrainKernels.local_fused_hc_post_bda_dres.Strict
