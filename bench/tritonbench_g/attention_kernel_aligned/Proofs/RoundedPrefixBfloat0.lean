import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixSuffix
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
theorem prefixBfloat_at_0 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixBfloat p)[0]'(by change 0<23; decide)) s=step (totalize A) ((prefixBfloat p)[0]'(by change 0<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixBfloat p)[0]'(by change 0<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixBfloat p)[0]'(by change 0<23; decide)) s := by
  constructor
  · simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixBfloat_at_1 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixBfloat p)[1]'(by change 1<23; decide)) s=step (totalize A) ((prefixBfloat p)[1]'(by change 1<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixBfloat p)[1]'(by change 1<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixBfloat p)[1]'(by change 1<23; decide)) s := by
  constructor
  · simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixBfloat_at_2 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixBfloat p)[2]'(by change 2<23; decide)) s=step (totalize A) ((prefixBfloat p)[2]'(by change 2<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixBfloat p)[2]'(by change 2<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixBfloat p)[2]'(by change 2<23; decide)) s := by
  constructor
  · simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixBfloat_at_3 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixBfloat p)[3]'(by change 3<23; decide)) s=step (totalize A) ((prefixBfloat p)[3]'(by change 3<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixBfloat p)[3]'(by change 3<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixBfloat p)[3]'(by change 3<23; decide)) s := by
  constructor
  · simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixBfloat_at_4 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixBfloat p)[4]'(by change 4<23; decide)) s=step (totalize A) ((prefixBfloat p)[4]'(by change 4<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixBfloat p)[4]'(by change 4<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixBfloat p)[4]'(by change 4<23; decide)) s := by
  constructor
  · simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixBfloat_at_5 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixBfloat p)[5]'(by change 5<23; decide)) s=step (totalize A) ((prefixBfloat p)[5]'(by change 5<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixBfloat p)[5]'(by change 5<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixBfloat p)[5]'(by change 5<23; decide)) s := by
  constructor
  · simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
