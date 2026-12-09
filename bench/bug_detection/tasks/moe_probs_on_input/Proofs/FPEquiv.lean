import VeriTile.Meta.Disprove
import bench.bug_detection.tasks.moe_probs_on_input.FPEquiv
import bench.bug_detection.tasks.moe_probs_on_input.Proofs.FP.Rounded

namespace VeriTile.Bench.BugDetection.moe_probs_on_input
open VeriTile Triton
open scoped VeriTile.Spec
noncomputable section

/-- The public equivalence is false: `Rounded.inequivalent` exhibits an input
within the standard bound and a rounding that admits the whole rule table on
which the two kernels store different outputs. -/
refutation inequivalence (R : Rules) : original ≡[R] candidate := by
  intro claim
  exact RoundedKernelPair.refutes R Rounded.inequivalent claim

#axiomsClean inequivalence
end
end VeriTile.Bench.BugDetection.moe_probs_on_input
