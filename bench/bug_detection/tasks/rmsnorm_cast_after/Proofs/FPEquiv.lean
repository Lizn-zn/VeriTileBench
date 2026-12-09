import VeriTile.Meta.Disprove
import bench.bug_detection.tasks.rmsnorm_cast_after.FPEquiv

namespace VeriTile.Bench.BugDetection.rmsnorm_cast_after
open VeriTile Triton FP.Structural
open scoped VeriTile.Spec
noncomputable section

/-- The two sides store their outputs in different precisions. -/
refutation inequivalence (R : Rules) : original ≡[R] candidate := by
  intro claim
  exact RoundedKernelPair.refutes_of_precision R (by decide) claim

#axiomsClean inequivalence

end
end VeriTile.Bench.BugDetection.rmsnorm_cast_after
