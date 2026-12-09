import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NExpertExecution
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source

namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
noncomputable section
set_option maxRecDepth 24500
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false
set_option pp.maxSteps 6500
set_option linter.unusedVariables false


theorem expert_load_safe (rest : Algebra Ext) (token slot : Nat)
    (tokenInside : token<16) (slotInside : slot<6) (bounds : RegionName → Nat)
    (hi : 96≤bounds "route_index") (hp : 96≤bounds "route_prob") (hx : 32768≤bounds "x") (hg : 167772160≤bounds "gate") (hu : 167772160≤bounds "up") (s : State Ext)
    (ready : Dispatch s token slot) :
    Safety.traceSafeList (profile rest) bounds expertLoadCode (s.setReg "slot" .nat [] (fun _=>slot)) := by
  simp [expertLoadCode,expertCode,tokenCode,expertStmt,emptyLoop,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.tokenIndex,ready.axes.hidden,ready.axes.intermediate,ready.index,read_word]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs,ready.tokenIndex,ready.axes.hidden,ready.axes.intermediate,ready.index,read_word]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | exact Nat.lt_of_lt_of_le (by omega) hi
    | (intro i; have a := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hi)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hi)
    | exact Nat.lt_of_lt_of_le (by omega) hp
    | (intro i; have a := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hp)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hp)
    | exact Nat.lt_of_lt_of_le (by omega) hx
    | (intro i; have a := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hx)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hx)
    | exact Nat.lt_of_lt_of_le (by omega) hg
    | (intro i; have a := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hg)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hg)
    | exact Nat.lt_of_lt_of_le (by omega) hu
    | (intro i; have a := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hu)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hu)


private theorem expert_dots_safe (rest : Algebra Ext) (token slot : Nat)
    (bounds : RegionName → Nat) (s : State Ext) (ready : ExpertInputs s token slot) :
    Safety.traceSafeList (profile rest) bounds expertDotsCode s := by
  simp [expertDotsCode, expertActivationCode, expertCode, tokenCode, expertStmt, emptyLoop,
    program, source, ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def,
    step, evalExpr, evalComputeOp, evalOp_unfold, State.setReg, Option.bind,
    ready.input, ready.gate, ready.up, dot16_available]

private theorem expert_pointwise_safe (M : Algebra Ext) (bounds : RegionName → Nat)
    (s : State Ext) (g u : Values Ext .bf16 [1,640])
    (gate : s.regs .bf16 [1,640] "g" = some g) (up : s.regs .bf16 [1,640] "u" = some u) :
    Safety.traceSafeList M bounds expertPointwiseCode s := by
  simp [expertPointwiseCode, expertActivationCode, expertCode, tokenCode, expertStmt, emptyLoop,
    program, source, ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    Safety.traceSafeList, Safety.stepSafe, Safety.safeExpr, Safety.safeCompute, Safety.safeOp.eq_def,
    step, evalExpr, evalComputeOp, evalOp_unfold, State.setReg, Option.bind, gate, up]

theorem expert_activation_safe (rest : Algebra Ext) (token slot : Nat)
    (bounds : RegionName → Nat) (s : State Ext) (ready : ExpertInputs s token slot) :
    Safety.traceSafeList (profile rest) bounds expertActivationCode s := by
  rw [activation_split, Safety.traceSafeList_append]
  refine ⟨expert_dots_safe rest token slot bounds s ready, ?_⟩
  intro next ran
  have same := Option.some.inj (ran.symm.trans (expertDots rest token slot s ready).property)
  subst next
  exact expert_pointwise_safe (profile rest) bounds _ _ _
    (gates_register rest token slot s ready) (up_register rest token slot s ready)


theorem expert_finish_safe (rest : Algebra Ext) (token slot : Nat)
    (tokenInside : token<16) (slotInside : slot<6) (bounds : RegionName → Nat)
    (hd : 167772160≤bounds "down") (hy : 32768≤bounds "out") (s : State Ext)
    (ready : ExpertActivated rest s token slot) :
    Safety.traceSafeList (profile rest) bounds expertFinishCode s := by
  simp [expertFinishCode,expertCode,tokenCode,expertStmt,emptyLoop,program,source,ComputeKernel.surfaceBody,
    VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.axes.hidden,ready.axes.intermediate,ready.tokenIndex,ready.expertIndex,ready.routingWeight,ready.activation,dot16_available]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,State.scatter_regs,ready.axes.hidden,ready.axes.intermediate,ready.tokenIndex,ready.expertIndex,ready.routingWeight,ready.activation,dot16_available]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | exact Nat.lt_of_lt_of_le (by omega) hd
    | (intro i; have a := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hd)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hd)
    | exact Nat.lt_of_lt_of_le (by omega) hy
    | (intro i; have a := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hy)
    | (intro i j; have a := i.isLt; have b := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hy)


end
end VeriTile.Triton.FP.MoETopKRenorm.OnN
