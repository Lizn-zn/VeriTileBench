import bench.pretrain_kernels.tasks.local_situ_glu_b30x30_transition_fwd.FPEquiv
import bench.bug_detection.RoundedStrictBridge
import bench.pretrain_kernels.tasks.local_situ_glu_b30x30_transition_fwd.Proofs.FP.Strict

namespace VeriTile.Bench.PretrainKernels.local_situ_glu_b30x30_transition_fwd
open VeriTile Triton FP.Structural
open scoped VeriTile.Spec
noncomputable section

/-- The two kernels store identical cells on every backend and every input,
so the public statement holds without using any rule. -/
specification equivalence (R : Rules) : original ≡[R] candidate :=
  RoundedKernelPair.of_strict R.assumptions original candidate rfl rfl rfl
    fun M allowed => Strict.agree M allowed

#axiomsClean equivalence

end
end VeriTile.Bench.PretrainKernels.local_situ_glu_b30x30_transition_fwd
