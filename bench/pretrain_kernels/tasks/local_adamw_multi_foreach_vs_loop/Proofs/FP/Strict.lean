import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Contract
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SourceGraph
import bench.support.FP.SingleLaunch

namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.Strict
open VeriTile Triton
open VeriTile.Bench.SingleLaunch
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 2000000
open FP.Structural
open scoped VeriTile.Spec

namespace SourceProof
theorem original_instance : Kernels.original=SourceGraph.source Bool.false := by rfl
theorem candidate_instance : Kernels.candidate=SourceGraph.source Bool.true := by rfl
theorem public_io {α : Type} : IO.FP.io α=SourceGraph.io α := by rfl
theorem public_admissible {α : Type} : @IO.FP.admissible α=@SourceGraph.admissible α := by rfl
end SourceProof

/-- On every backend and for every input set, the two launches store the same
output cells and leave the same exterior. -/
theorem agree {α : Type} [Inhabited α] (M : Algebra α)
    (Allowed : (IO.FP.io α).Inputs → Prop) :
    ProgramIO.Implementation.Equivalent
      (single (io := IO.FP.io α) Kernels.original M fun vals => IO.FP.admissible vals ∧ Allowed vals)
      (single (io := IO.FP.io α) Kernels.candidate M fun vals => IO.FP.admissible vals ∧ Allowed vals) := by
  exact SourceGraph.equivalent M Allowed

#axiomsClean SourceProof.original_instance
#axiomsClean SourceProof.candidate_instance
#axiomsClean SourceProof.public_io
#axiomsClean SourceProof.public_admissible
#axiomsClean agree

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.Strict
