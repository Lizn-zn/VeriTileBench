import bench.pretrain_kernels.tasks.local_mtp_roll_fwd.FPEquiv
import bench.pretrain_kernels.tasks.local_mtp_roll_fwd.Proofs.FP.Strict

namespace VeriTile.Bench.PretrainKernels.local_mtp_roll_fwd
open VeriTile Triton
open scoped VeriTile.Spec
noncomputable section

/-- The forward roll only changes the handling of the trailing zero. Every
rounded-real backend preserves zero in both the literal and BF16 casts.
All active input cells, the index shift, output cells, access safety and
the exterior frame are checked by `Strict.agree`. The domain has a
whole-table witness `Strict.legal_domain`. -/
specification equivalence (R : Rules) : original ≡[R] candidate :=
  RoundedKernelPair.of_strict_on R.assumptions original candidate rfl rfl rfl
    Strict.RollProof.ZeroPreserved Strict.RollProof.rounded_zero
    (fun M h allowed => Strict.agree M h allowed)

#axiomsClean equivalence
end
end VeriTile.Bench.PretrainKernels.local_mtp_roll_fwd
