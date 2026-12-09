import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.KernelReplay
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.EmbeddingOneHot.SourceGraph
import bench.support.FP.PortTable
import bench.support.FP.DenseTile
import bench.support.FP.Rounded.Exact
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.StableTopK.Trace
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
import bench.support.FP.Lemmas.MaskFill.Witness
import bench.support.FP.Lemmas.MaskFill.WitnessValues
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtWords
import bench.support.FP.Lemmas.MoETopKRenorm.Choice
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertActivationRun
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertLoops
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertStep
import bench.support.FP.Lemmas.MoETopKRenorm.ExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtChoice
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertActivationRun
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertLoops
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertStep
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.ExtMatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbability
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityWords
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore
import bench.support.FP.Lemmas.MoETopKRenorm.ExtShared
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSharedOutput
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSourceGraph
import bench.support.FP.Lemmas.MoETopKRenorm.Inputs
import bench.support.FP.Lemmas.MoETopKRenorm.MatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Probability
import bench.support.FP.Lemmas.MoETopKRenorm.ProbabilityTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ProbabilityWords
import bench.support.FP.Lemmas.MoETopKRenorm.RouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.RouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.Score
import bench.support.FP.Lemmas.MoETopKRenorm.Shared
import bench.support.FP.Lemmas.MoETopKRenorm.SharedOutput
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)

open VeriTile.Triton.FP.MoETopKRenorm (emptyLoop)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 19000
set_option maxHeartbeats 6200000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def weightAt (s : State Ext) (token slot : Nat) : Ext :=
  (s.mem "route_prob" (token*6+slot)).read .bf16

def weightedInput (M : Algebra Ext) (s : State Ext) (token slot : Nat) : Values Ext .bf16 [1,2048] :=
  fun i=>M.cast none .bf16 .bf16 (M.binary p32 .bf16 .mul (weightAt s token slot) (tokenInput s.mem token i))

def picked (M : Algebra Ext) (s : State Ext) (token slot : Nat) : State Ext :=
  let loop := s.setReg "slot" .nat [] (fun _=>slot)
  let expert := loop.setReg "expert" .nat [] (fun _=>slot)
  let weights := expert.setReg "weight" .bf16 [] (fun _=>weightAt s token slot)
  let loaded := weights.setReg "xin" .bf16 [1,2048] (tokenInput s.mem token)
  loaded.setReg "xin" .bf16 [1,2048] (weightedInput M s token slot)

def projectedInputs (s : State Ext) (slot : Nat) : State Ext :=
  (s.setReg "wg" .bf16 [2048,640] (gateInput s.mem "gate" slot)).setReg
    "wu" .bf16 [2048,640] (gateInput s.mem "up" slot)

theorem picked_axes (M : Algebra Ext) (s : State Ext) (token slot : Nat) (ready : Dispatch s token slot) :
    Axes (picked M s token slot) := by
  constructor <;> simp [picked,State.setReg,ready.axes.tokens,ready.axes.hidden,ready.axes.experts,
    ready.axes.slots,ready.axes.intermediate]

end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt

namespace VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoEProbabilitiesOnInput.Reference
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 19000
set_option maxHeartbeats 6200000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


theorem pick_run (M : Algebra Ext) (s : State Ext) (token slot : Nat) (ready : Dispatch s token slot) :
    run M pickCode (s.setReg "slot" .nat [] (fun _=>slot))=some (picked M s token slot) := by
  simp [pickCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,
    Broadcast.leftIndex,Broadcast.rightIndex,ComputeDType.eraseDType,TileShape.axisDim,
    ready.tokenIndex,ready.axes.hidden,ready.index,read_word,picked,weightAt,tokenInput,weightedInput,
    ofFloat,toFloat,Function.comp_apply] <;> rfl

theorem weights_run (M : Algebra Ext) (s : State Ext) (slot : Nat) (ready : Axes s)
    (selected : s.regs .nat [] "expert"=some (fun _=>slot)) :
    run M projectionInputCode s=some (projectedInputs s slot) := by
  simp [projectionInputCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,
    Broadcast.leftIndex,Broadcast.rightIndex,ComputeDType.eraseDType,TileShape.axisDim,
    ready.hidden,ready.intermediate,selected,projectedInputs,gateInput] <;> rfl

theorem pick_safe (M : Algebra Ext) (s : State Ext) (token slot : Nat) (ready : Dispatch s token slot)
    (tokenInside : token<16) (slotInside : slot<6) (b : RegionName → Nat)
    (hi : 96≤b "route_index") (hp : 96≤b "route_prob") (hx : 32768≤b "x") :
    Safety.traceSafeList M b pickCode (s.setReg "slot" .nat [] (fun _=>slot)) := by
  simp [pickCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,
    ComputeDType.eraseDType,TileShape.axisDim,ready.tokenIndex,ready.axes.hidden,ready.index,read_word]
  repeat' apply And.intro
  all_goals first
    | exact True.intro
    | exact Nat.lt_of_lt_of_le (by omega) hi
    | exact Nat.lt_of_lt_of_le (by omega) hp
    | (intro i; have a := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hx)
    | (intro i j; have a := i.isLt; have z := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hx)

theorem weights_safe (M : Algebra Ext) (s : State Ext) (slot : Nat) (slotInside : slot<6)
    (ready : Axes s) (selected : s.regs .nat [] "expert"=some (fun _=>slot))
    (b : RegionName → Nat) (hg : 167772160≤b "gate") (hu : 167772160≤b "up") :
    Safety.traceSafeList M b projectionInputCode s := by
  simp [projectionInputCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,
    ComputeDType.eraseDType,TileShape.axisDim,ready.hidden,ready.intermediate,selected]
  repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have a := i.isLt; have z := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hg)
    | (intro i j; have a := i.isLt; have z := j.isLt; exact Nat.lt_of_lt_of_le (by omega) hu)


end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt

