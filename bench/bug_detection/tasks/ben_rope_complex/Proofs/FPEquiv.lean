import bench.bug_detection.tasks.ben_rope_complex.FPEquiv
import bench.bug_detection.tasks.ben_rope_complex.Proofs.FP.Rounded

namespace VeriTile.Bench.BugDetection.ben_rope_complex
open VeriTile Triton
open scoped VeriTile.Spec
noncomputable section

/-- The public equivalence holds: negation is exact and every rounding that
admits the rule table is odd, so `round((−z)·sin) = −round(z·sin)` and the
negated-partner sum equals the complex difference in every output cell. -/
specification equivalence (R : Rules) : original ≡[R] candidate :=
  RoundedKernelPair.of_equivalent R rfl Rounded.equivalent

#axiomsClean equivalence
end
end VeriTile.Bench.BugDetection.ben_rope_complex
