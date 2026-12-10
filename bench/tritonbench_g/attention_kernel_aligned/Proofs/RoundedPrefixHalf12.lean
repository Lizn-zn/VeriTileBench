import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrefixSuffix
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
theorem prefixHalf_at_12 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixHalf p)[12]'(by change 12<23; decide)) s=step (totalize A) ((prefixHalf p)[12]'(by change 12<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixHalf p)[12]'(by change 12<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixHalf p)[12]'(by change 12<23; decide)) s := by
  constructor
  · simp only [prefixHalf,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixHalf,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixHalf_at_13 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixHalf p)[13]'(by change 13<23; decide)) s=step (totalize A) ((prefixHalf p)[13]'(by change 13<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixHalf p)[13]'(by change 13<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixHalf p)[13]'(by change 13<23; decide)) s := by
  constructor
  · simp only [prefixHalf,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixHalf,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixHalf_at_14 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixHalf p)[14]'(by change 14<23; decide)) s=step (totalize A) ((prefixHalf p)[14]'(by change 14<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixHalf p)[14]'(by change 14<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixHalf p)[14]'(by change 14<23; decide)) s := by
  constructor
  · simp only [prefixHalf,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixHalf,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixHalf_at_15 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixHalf p)[15]'(by change 15<23; decide)) s=step (totalize A) ((prefixHalf p)[15]'(by change 15<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixHalf p)[15]'(by change 15<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixHalf p)[15]'(by change 15<23; decide)) s := by
  constructor
  · simp only [prefixHalf,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixHalf,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixHalf_at_16 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixHalf p)[16]'(by change 16<23; decide)) s=step (totalize A) ((prefixHalf p)[16]'(by change 16<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixHalf p)[16]'(by change 16<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixHalf p)[16]'(by change 16<23; decide)) s := by
  constructor
  · simp only [prefixHalf,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixHalf,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl

theorem prefixHalf_at_17 (A : Algebra Ext) (p : Parameters) (s : State Ext) :
    step A ((prefixHalf p)[17]'(by change 17<23; decide)) s=step (totalize A) ((prefixHalf p)[17]'(by change 17<23; decide)) s ∧
    ∀ b, Safety.stepSafe A b ((prefixHalf p)[17]'(by change 17<23; decide)) s ↔ Safety.stepSafe (totalize A) b ((prefixHalf p)[17]'(by change 17<23; decide)) s := by
  constructor
  · simp only [prefixHalf,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
  · intro b
    simp only [prefixHalf,List.getElem_cons_zero,List.getElem_cons_succ,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,numericLe,natLt,integralFloorDiv,integralMod,bop,ofFloat,toFloat,ComputeDType.eraseDType,totalize,boundaryZero,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
    all_goals try rfl
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
