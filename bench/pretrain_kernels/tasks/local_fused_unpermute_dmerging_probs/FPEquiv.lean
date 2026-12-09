import bench.bug_detection.RoundedKernelPair
import bench.pretrain_kernels.tasks.local_fused_unpermute_dmerging_probs.IO

namespace VeriTile.Bench.PretrainKernels.local_fused_unpermute_dmerging_probs
open VeriTile Triton FP.Structural
open scoped VeriTile.Spec
noncomputable section

/-- Both launches use the task's public IO and input contract, read in the
rounded-real model: values are extended reals and every primitive is its exact
real function followed by one rounding. -/
def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext) (fun vals => IO.FP.admissible vals ∧ IO.FP.metadataAdmissible RoundedKernelPair.decode vals) where
  launches := fun _ => [.single Kernels.original]
  outputPrecision := [.bf16]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext) (fun vals => IO.FP.admissible vals ∧ IO.FP.metadataAdmissible RoundedKernelPair.decode vals) where
  launches := fun _ => [.single Kernels.candidate]
  outputPrecision := [.bf16]

/-- The eleven scalar fp32 rules and fused multiply-add contraction. -/
abbrev Rules := RoundedKernelPair.Rules

/-- Named goal used by the task catalog. By `RoundedKernelPair.equiv_iff` it
says: under every rounding that admits the rule table, on every admissible
input within the standard bound, both kernels run safely and store the same
outputs. -/
def equivalenceProblem (R : Rules) : Prop := original ≡[R] candidate

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem R

end
end VeriTile.Bench.PretrainKernels.local_fused_unpermute_dmerging_probs
