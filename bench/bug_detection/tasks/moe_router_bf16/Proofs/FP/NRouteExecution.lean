import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NScore
import bench.support.FP.SiluExpansion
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
set_option maxRecDepth 21000
set_option maxHeartbeats 4800000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option pp.maxSteps 6000
set_option linter.unusedVariables false


def routeStep (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords slot)) :
    {t : State Ext // run (profile rest) routingCode (s.setReg "slot" .nat [] (fun _=>slot))=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [routingCode,routingStmt,emptyLoop,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.axes.tokens,ready.axes.experts,ready.lanes,exact_indexed rest (some .fp32) slot inside,exact_maximum rest (some .fp32) slot inside]
  erw [exact_indexed rest (some .fp32) slot inside]
  simp [Option.map,State.setReg,ready.lanes,ready.axes.tokens,ready.axes.experts,
    exact_maximum rest (some .fp32) slot inside,store,State.scatter_regs,bop,Broadcast.leftIndex,Broadcast.rightIndex]
  erw [exact_maximum rest (some .fp32) slot inside]

theorem route_safe (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hi : 96≤bounds "route_index") (hp : 96≤bounds "route_score") (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords slot)) :
    Safety.traceSafeList (profile rest) bounds routingCode (s.setReg "slot" .nat [] (fun _=>slot)) := by
  simp [routingCode,routingStmt,emptyLoop,program,source,VeriTile.Triton.FP.MoETopKRenorm.Reference.Kernels.original,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.axes.tokens,ready.axes.experts,ready.lanes,exact_indexed rest (some .fp32) slot inside,exact_maximum rest (some .fp32) slot inside]
  all_goals try erw [exact_indexed rest (some .fp32) slot inside]
  all_goals try simp [Option.map,State.setReg,ready.lanes,ready.axes.tokens,ready.axes.experts,
    exact_maximum rest (some .fp32) slot inside,store,State.scatter_regs,bop,Broadcast.leftIndex,Broadcast.rightIndex,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,numeric,natLt,natLe,numericEq]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i; have bound := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hi)
    | (intro i; have bound := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hp)


end
end VeriTile.Triton.FP.MoETopKRenorm.OnN
