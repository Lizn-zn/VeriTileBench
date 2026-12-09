import VeriTile.Meta.Disprove
import bench.bug_detection.tasks.mlp_gelu_exact_vs_tanh.FPEquiv
import bench.bug_detection.tasks.mlp_gelu_exact_vs_tanh.Proofs.FP.Rounded

namespace VeriTile.Bench.BugDetection.mlp_gelu_exact_vs_tanh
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
end VeriTile.Bench.BugDetection.mlp_gelu_exact_vs_tanh
