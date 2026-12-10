import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixSuffix
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
theorem prefixBfloat_at_18 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixBfloat p)[18]'(by change 18<23; decide)) s=step (totalize A) ((prefixBfloat p)[18]'(by change 18<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixBfloat p)[18]'(by change 18<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixBfloat p)[18]'(by change 18<23; decide)) s := by
  constructor
  · simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixBfloat_at_19 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixBfloat p)[19]'(by change 19<23; decide)) s=step (totalize A) ((prefixBfloat p)[19]'(by change 19<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixBfloat p)[19]'(by change 19<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixBfloat p)[19]'(by change 19<23; decide)) s := by
  constructor
  · simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixBfloat_at_20 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixBfloat p)[20]'(by change 20<23; decide)) s=step (totalize A) ((prefixBfloat p)[20]'(by change 20<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixBfloat p)[20]'(by change 20<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixBfloat p)[20]'(by change 20<23; decide)) s := by
  constructor
  · simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixBfloat_at_21 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixBfloat p)[21]'(by change 21<23; decide)) s=step (totalize A) ((prefixBfloat p)[21]'(by change 21<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixBfloat p)[21]'(by change 21<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixBfloat p)[21]'(by change 21<23; decide)) s := by
  constructor
  · simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixBfloat_at_22 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixBfloat p)[22]'(by change 22<23; decide)) s=step (totalize A) ((prefixBfloat p)[22]'(by change 22<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixBfloat p)[22]'(by change 22<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixBfloat p)[22]'(by change 22<23; decide)) s := by
  constructor
  · simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixBfloat,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
