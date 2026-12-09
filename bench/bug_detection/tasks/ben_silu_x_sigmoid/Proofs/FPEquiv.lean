import bench.bug_detection.tasks.ben_silu_x_sigmoid.FPEquiv
import bench.bug_detection.tasks.ben_silu_x_sigmoid.Proofs.FP.Rounded

namespace VeriTile.Bench.BugDetection.ben_silu_x_sigmoid
open VeriTile Triton
open scoped VeriTile.Spec
noncomputable section

/-- The public equivalence holds: both kernels widen to fp32 and compute
`xf * tl.sigmoid(xf)` with the same tagged operations, so they store the same
outputs under every rounding. -/
specification equivalence (R : Rules) : original ≡[R] candidate :=
  RoundedKernelPair.of_equivalent R rfl Rounded.equivalent

#axiomsClean equivalence
end
end VeriTile.Bench.BugDetection.ben_silu_x_sigmoid
