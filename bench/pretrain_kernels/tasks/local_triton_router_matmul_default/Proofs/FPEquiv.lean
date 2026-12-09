import bench.pretrain_kernels.tasks.local_triton_router_matmul_default.FPEquiv
import bench.bug_detection.RoundedStrictBridge
import bench.pretrain_kernels.tasks.local_triton_router_matmul_default.Proofs.FP.Strict

namespace VeriTile.Bench.PretrainKernels.local_triton_router_matmul_default
open VeriTile Triton FP.Structural
open scoped VeriTile.Spec
noncomputable section

/-- The two kernels store identical cells on every backend that supports the
primitives they call, and every rounded-real backend does. The public
statement therefore holds without using any rule. -/
specification equivalence (R : Rules) : original ≡[R] candidate := by
  refine RoundedKernelPair.of_strict_on R.assumptions original candidate rfl rfl rfl
    (fun M => ∃ f, FP.TritonRouterMatmul.DotSupported M 65 f) (fun r plans => ?_)
    (fun M ⟨f, hf⟩ allowed => Strict.agree M f hf allowed)
  unfold FP.TritonRouterMatmul.DotSupported
  rounded_total

#axiomsClean equivalence

end
end VeriTile.Bench.PretrainKernels.local_triton_router_matmul_default
