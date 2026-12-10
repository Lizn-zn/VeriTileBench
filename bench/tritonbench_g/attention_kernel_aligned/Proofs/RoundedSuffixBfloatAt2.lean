import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixSuffix
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
theorem suffixBfloat_at_2 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((suffixBfloat p)[2]'(by change 2<3; decide)) s=step (totalize A) ((suffixBfloat p)[2]'(by change 2<3; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((suffixBfloat p)[2]'(by change 2<3; decide)) s ↔ Safety.stepSafe (totalize A) b ((suffixBfloat p)[2]'(by change 2<3; decide)) s := by
  constructor
  · simp only [suffixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [suffixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
