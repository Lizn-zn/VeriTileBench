import bench.tritonbench_g.attention_kernel.Proofs.RoundedBodySteps
namespace VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
/-- Sufficient migration condition: the Legacy single default-cast port has
the same rounding at both actual narrow conversion slots. -/
def CastSlots (r : Rounding) : Prop :=
  (∀ x : ℝ, r.round none none .fp16 x = r.round none (some .fp32) .fp16 x) ∧
  (∀ x : ℝ, r.round none none .bf16 x = r.round none (some .fp32) .bf16 x)
end
end VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
