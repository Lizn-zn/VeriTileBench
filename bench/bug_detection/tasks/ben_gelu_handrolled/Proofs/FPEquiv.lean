import bench.bug_detection.tasks.ben_gelu_handrolled.FPEquiv

namespace VeriTile.Bench.BugDetection.ben_gelu_handrolled
open VeriTile Triton FP.Structural
open scoped VeriTile.Spec
noncomputable section

/-- The two checked-in kernel definitions are equal, including casts and
stores. -/
theorem kernel_pair_eq : Kernels.original = Kernels.candidate := rfl

/-- The two programs are the same program, so the public statement holds
without using any rule. -/
specification equivalence (R : Rules) : original ≡[R] candidate := by
  have same : candidate = original := by
    unfold original candidate
    rw [kernel_pair_eq]
  rw [same]
  exact Spec.FloatingPoint.refl _

#axiomsClean kernel_pair_eq
#axiomsClean equivalence

end
end VeriTile.Bench.BugDetection.ben_gelu_handrolled
