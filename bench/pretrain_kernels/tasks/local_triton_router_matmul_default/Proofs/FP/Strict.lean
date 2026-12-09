import bench.pretrain_kernels.tasks.local_triton_router_matmul_default.Contract
import bench.pretrain_kernels.tasks.local_triton_router_matmul_default.Proofs.FP.Graph
import bench.support.FP.SingleLaunch

namespace VeriTile.Bench.PretrainKernels.local_triton_router_matmul_default.Strict
open VeriTile Triton
open VeriTile.Bench.SingleLaunch
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 2000000
open FP.Structural
open scoped VeriTile.Spec

namespace ScratchProof
/-- The complete original body, including operand layouts and every cast. -/
theorem original_instance : Kernels.original = FP.TritonRouterMatmul.source Bool.false := by rfl

/-- The complete candidate body with its original scratch buffers. -/
theorem candidate_instance : Kernels.candidate = FP.TritonRouterMatmul.source Bool.true := by rfl

/-- The complete public IO layout, with all typed input/output/scratch cells. -/
theorem public_io (α : Type) : IO.FP.io α = FP.TritonRouterMatmul.io α := by rfl
end ScratchProof

/-- On every backend and for every input set, the two launches store the same
output cells and leave the same exterior. -/
theorem agree {α : Type} [Inhabited α] (M : Algebra α)
   (dotFn : FP.TritonRouterMatmul.DotFn α 65) (hdot : FP.TritonRouterMatmul.DotSupported M 65 dotFn)
    (Allowed : (IO.FP.io α).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (io := IO.FP.io α) Kernels.original M fun vals => IO.FP.admissible vals ∧ Allowed vals)
      (single (io := IO.FP.io α) Kernels.candidate M fun vals => IO.FP.admissible vals ∧ Allowed vals) := by
 exact FP.TritonRouterMatmul.equivalent M dotFn hdot (fun vals => IO.FP.admissible vals ∧ Allowed vals)

#axiomsClean ScratchProof.original_instance
#axiomsClean ScratchProof.candidate_instance
#axiomsClean ScratchProof.public_io
#axiomsClean agree

end
end VeriTile.Bench.PretrainKernels.local_triton_router_matmul_default.Strict
