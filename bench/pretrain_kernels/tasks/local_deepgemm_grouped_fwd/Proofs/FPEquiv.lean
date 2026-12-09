import bench.pretrain_kernels.tasks.local_deepgemm_grouped_fwd.FPEquiv
import bench.bug_detection.RoundedStrictBridge
import bench.pretrain_kernels.tasks.local_deepgemm_grouped_fwd.Proofs.FP.Strict

namespace VeriTile.Bench.PretrainKernels.local_deepgemm_grouped_fwd
open VeriTile Triton FP.Structural
open scoped VeriTile.Spec
noncomputable section

/-- The two kernels store identical cells on every backend that supports the
primitives they call, and every rounded-real backend does. The public
statement therefore holds without using any rule. -/
specification equivalence (R : Rules) : original ≡[R] candidate := by
  refine RoundedKernelPair.of_strict_on R.assumptions original candidate rfl rfl rfl
    (fun M => (∃ f, FP.DeepGemmGroupedForward.DotSupported1 M 128 f) ∧ ∃ g, FP.DeepGemmGroupedForward.DotSupported2 M 128 g) (fun r plans => ⟨?_, ?_⟩)
    (fun M ⟨⟨f, hf⟩, g, hg⟩ allowed => Strict.agree M f hf g hg allowed)
  · unfold FP.DeepGemmGroupedForward.DotSupported1
    rounded_total
  · unfold FP.DeepGemmGroupedForward.DotSupported2
    rounded_total

#axiomsClean equivalence

end
end VeriTile.Bench.PretrainKernels.local_deepgemm_grouped_fwd
