import bench.bug_detection.tasks.swiglu__default.FPEquiv
import bench.bug_detection.tasks.swiglu__default.Proofs.FP.Rounded

namespace VeriTile.Bench.BugDetection.swiglu__default
open VeriTile Triton
open scoped VeriTile.Spec
noncomputable section

/-- The public equivalence holds: every entry of a bf16 matrix product depends
only on its row, its column and the accumulation plan for the inner length, so
the packed product reproduces both separate products column by column under
each rounding that admits the rule table. No numerical rule is used. -/
specification equivalence (R : Rules) : original ≡[R] candidate :=
  RoundedKernelPair.of_equivalent R rfl Rounded.equivalent

#axiomsClean equivalence
end
end VeriTile.Bench.BugDetection.swiglu__default
