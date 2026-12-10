import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedWitness

namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole
open scoped VeriTile.Spec
noncomputable section

/-- Independently serialized full grid, retaining the actual fp16 source. -/
specification equivalenceFp16 (p : Parameters) (R : Rules) : originalFp16 p ≡[R] candidateFp16 p :=
  completeFp16 p R

/-- Independently serialized full grid, retaining the actual bf16 source. -/
specification equivalenceBf16 (p : Parameters) (R : Rules) : originalBf16 p ≡[R] candidateBf16 p :=
  completeBf16 p R

#axiomsClean equivalenceFp16
#axiomsClean equivalenceBf16
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
