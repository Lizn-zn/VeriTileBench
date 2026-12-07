import bench.bug_detection.tasks.ben_col_parallel_tp2.FPEquiv
import bench.bug_detection.tasks.ben_col_parallel_tp2.Proofs.FP.Rounded

namespace VeriTile.Bench.BugDetection.ben_col_parallel_tp2
open VeriTile Triton
open scoped VeriTile.Spec
noncomputable section

/-- The public equivalence holds: every entry of a bf16 matrix product depends
only on its row, its column and the accumulation plan for the inner length, so
each column shard reproduces its half of the full product under
each rounding that admits the rule table. No numerical rule is used. -/
specification equivalence (R : Rules) : original ≡[R] candidate :=
  RoundedKernelPair.of_equivalent R rfl Rounded.equivalent

#axiomsClean equivalence
end
end VeriTile.Bench.BugDetection.ben_col_parallel_tp2
