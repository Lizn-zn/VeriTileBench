import bench.pretrain_kernels.tasks.local_expert_bias_update_zero_mean.FPEquiv
import bench.bug_detection.RoundedStrictBridge
import bench.pretrain_kernels.tasks.local_expert_bias_update_zero_mean.Proofs.FP.Strict

namespace VeriTile.Bench.PretrainKernels.local_expert_bias_update_zero_mean
open VeriTile Triton FP.Structural
open scoped VeriTile.Spec
noncomputable section

/-- The two kernels store identical cells on every backend that supports the
primitives they call, and every rounded-real backend does. The public
statement therefore holds without using any rule. -/
specification equivalence (R : Rules) : original ≡[R] candidate :=
  RoundedKernelPair.of_strict_on R.assumptions original candidate rfl rfl rfl
    (fun M => ∃ lt, M.compareLt none .real = some lt) (fun _ _ => ⟨_, rfl⟩)
    (fun M ⟨lt, hlt⟩ allowed => Strict.agree M lt hlt allowed)

#axiomsClean equivalence

end
end VeriTile.Bench.PretrainKernels.local_expert_bias_update_zero_mean
