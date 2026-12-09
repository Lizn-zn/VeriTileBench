import bench.bug_detection.tasks.ben_chunked_reduction.FPEquiv
import bench.bug_detection.tasks.ben_chunked_reduction.Proofs.FP.Rounded

namespace VeriTile.Bench.BugDetection.ben_chunked_reduction
open VeriTile Triton
open scoped VeriTile.Spec
noncomputable section

/-- The public equivalence holds: reordering the fp32 reduction trees keeps
every stored output under each rounding that admits the rule table, on inputs
within the standard bound. The proof uses the associativity, commutativity and
zero rules of the table. -/
specification equivalence (R : Rules) : original ≡[R] candidate :=
  RoundedKernelPair.of_equivalent R rfl Rounded.equivalent

#axiomsClean equivalence
end
end VeriTile.Bench.BugDetection.ben_chunked_reduction
