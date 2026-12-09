import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.Model
import bench.support.FP.DenseTile
import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Single
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.MoEPacked.Source
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtFullSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericFrames
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtGraph
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtReadLane
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtSafety
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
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
import bench.support.FP.Lemmas.MoEPacked.NChoice
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NScore
import bench.support.FP.Lemmas.MoEPacked.NWords
import bench.support.FP.Lemmas.MoEPacked.PrefixSource
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.support.FP.Lemmas.MoERouterBF16.NExpertModel
import bench.support.FP.Lemmas.MoERouterBF16.NExpertValues
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.MoERouterBF16.NScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 21000
set_option maxHeartbeats 4800000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option pp.maxSteps 6000

def routeStep (tokens : Nat) (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters tokens s (remainingWords tokens slot)) :
    {t : State Ext // run (profile rest) (routingCode tokens) (s.setReg "slot" .nat [] (fun _=>slot))=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [routingCode,routingStmt,emptyLoop,prefixCode,prefixTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.axes.tokensAxis,ready.axes.experts,ready.lanes,exact_indexed tokens rest (some .fp32) slot inside,exact_maximum tokens rest (some .fp32) slot inside]
  erw [exact_indexed tokens rest (some .fp32) slot inside]
  simp [Option.map,State.setReg,ready.lanes,ready.axes.tokensAxis,ready.axes.experts,
    exact_maximum tokens rest (some .fp32) slot inside,store,State.scatter_regs,bop,Broadcast.leftIndex,Broadcast.rightIndex]
  erw [exact_maximum tokens rest (some .fp32) slot inside]

theorem route_safe (tokens : Nat) (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hi : tokens*6≤bounds "route_index") (hp : tokens*6≤bounds "route_score") (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters tokens s (remainingWords tokens slot)) :
    Safety.traceSafeList (profile rest) bounds (routingCode tokens) (s.setReg "slot" .nat [] (fun _=>slot)) := by
  simp [routingCode,routingStmt,emptyLoop,prefixCode,prefixTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.axes.tokensAxis,ready.axes.experts,ready.lanes,exact_indexed tokens rest (some .fp32) slot inside,exact_maximum tokens rest (some .fp32) slot inside]
  all_goals try erw [exact_indexed tokens rest (some .fp32) slot inside]
  all_goals try simp [Option.map,State.setReg,ready.lanes,ready.axes.tokensAxis,ready.axes.experts,
    exact_maximum tokens rest (some .fp32) slot inside,store,State.scatter_regs,bop,Broadcast.leftIndex,Broadcast.rightIndex,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,numeric,natLt,natLe,numericEq]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i; have bound := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hi)
    | (intro i; have bound := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hp)

#axiomsClean route_safe
end
end VeriTile.Triton.FP.MoEPacked.OnN

