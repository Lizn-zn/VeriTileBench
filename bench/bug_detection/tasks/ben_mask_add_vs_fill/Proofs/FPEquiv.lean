import bench.bug_detection.tasks.ben_mask_add_vs_fill.FPEquiv
import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.CondEquivalent

namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill
open VeriTile.Bench.Lemmas.MaskFill
open VeriTile Triton
open scoped VeriTile.Spec
noncomputable section

/-- The public equivalence holds: the additive mask (`0` or `-inf`) and the masked fill
give the same scores lane by lane, since every `q·k` entry is finite under the
rule table (its row `MMA-ADD-ZERO` makes padding zeros exact). -/
specification equivalence (R : Rules) : original ≡[R] candidate :=
  RoundedKernelPair.of_equivalent R rfl CondEquivalent.equivalent

#axiomsClean equivalence
end
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill
