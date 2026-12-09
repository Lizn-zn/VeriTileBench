import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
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
import bench.support.FP.Lemmas.StableTopK.Trace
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
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoEPacked.NGateOriginal
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NLayout
import bench.support.FP.Lemmas.MoEPacked.NPackStore
import bench.support.FP.Lemmas.MoEPacked.NProbability
import bench.support.FP.Lemmas.MoEPacked.NProjectionInput
import bench.support.FP.Lemmas.MoEPacked.NSlot
import bench.support.FP.Lemmas.MoEPacked.NSlotScan
import bench.support.FP.Lemmas.MoEPacked.NToken
import bench.support.FP.Lemmas.MoEPacked.NWords
import bench.support.FP.Lemmas.MoEPacked.PackSource
import bench.support.FP.Lemmas.MoEPacked.PrefixSource
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.support.FP.Lemmas.MoERouterBF16.NExpertModel
import bench.support.FP.Lemmas.MoERouterBF16.NExpertValues
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NMatrixTrace
import bench.support.FP.Lemmas.MoERouterBF16.NProbabilityTrace
import bench.support.FP.Lemmas.MoERouterBF16.NProbabilityWords
import bench.support.FP.Lemmas.MoERouterBF16.NRouteLoop
import bench.support.FP.Lemmas.MoERouterBF16.NRouteMemory
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.MoERouterBF16.NScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 24000
set_option maxHeartbeats 13000000
set_option linter.unusedSimpArgs false

def packedInputCode (tokens : Nat) := (projectionTail Bool.true tokens).take 4

def gateDotAndSplit (tokens : Nat) := ((projectionTail Bool.true tokens).drop 4).take 4

def packedGateMatrix (mem : RegionName→Nat→Cell Ext) (expert : Nat) :
    Values Ext .bf16 [2048,1280] :=
  fun i =>
    if i.2.1.val<640 then
      (mem "gate" (expert*1310720+i.2.1.val*2048+i.1.val)).read .bf16
    else
      (mem "up" (expert*1310720+(i.2.1.val-640)*2048+i.1.val)).read .bf16

theorem packed_column_gate (mem : RegionName→Nat→Cell Ext) (expert : Nat)
    (row : Fin 2048) (col : Fin 640) :
    packedGateMatrix mem expert (row,packedColumn (0:Fin 2) col,PUnit.unit) =
      gateMatrix mem "gate" expert (row,col,PUnit.unit) := by
  simp [packedGateMatrix,packedColumn,gateMatrix,show ((0:Fin 2).val)=0 from rfl,col.isLt]

theorem packed_column_up (mem : RegionName→Nat→Cell Ext) (expert : Nat)
    (row : Fin 2048) (col : Fin 640) :
    packedGateMatrix mem expert (row,packedColumn (1:Fin 2) col,PUnit.unit) =
      gateMatrix mem "up" expert (row,col,PUnit.unit) := by
  have right : ¬(1*640+col.val<640) := by omega
  simp [packedGateMatrix,packedColumn,gateMatrix,show ((1:Fin 2).val)=1 from rfl,right,
    show ¬640+col.val<640 by omega,show 640+col.val-640=col.val by omega]

def packedInputs (M : Algebra Ext) (tokens expert : Nat) (s : State Ext)
    (ready : GateReady tokens expert s) :
    {t : State Ext // run M (packedInputCode tokens) s=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [packedInputCode,projectionTail,projectionCode,branchBody,expertBody,candidateTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,Option.map,numeric,numericLt,numericLe,natLt,natLe,
    bop,Region.cast,ComputeDType.eraseDType,State.setReg,Broadcast.leftIndex,Broadcast.rightIndex,
    ready.axes.hidden,ready.expertReg,ofFloat,toFloat]
  rfl

theorem packed_input_regs (M : Algebra Ext) (tokens expert : Nat) (s : State Ext)
    (ready : GateReady tokens expert s) :
    (packedInputs M tokens expert s ready).val.regs .bf16 [2048,1280] "wp" =
      some (packedGateMatrix s.mem expert) := by
  simp [packedInputs,State.setReg,ofFloat,toFloat,packedGateMatrix,Broadcast.leftIndex,Broadcast.rightIndex,
    numeric,numericLt,numericLe,natLt,natLe,bop,Option.map]
  funext i
  by_cases left : i.2.1.val<640
  · simp [packedGateMatrix,left]
  · have right : 640 ≤ i.2.1.val := Nat.le_of_not_gt left
    simp [packedGateMatrix,left,right]

theorem packed_input_safe (M : Algebra Ext) (tokens expert : Nat) (s : State Ext)
    (ready : GateReady tokens expert s) (expertFits : expert<128)
    (b : RegionName→Nat) (hg : 167772160≤b "gate") (hu : 167772160≤b "up") :
    Safety.traceSafeList M b (packedInputCode tokens) s := by
  simp [packedInputCode,projectionTail,projectionCode,branchBody,expertBody,candidateTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    Option.bind,Option.map,numeric,numericLt,numericLe,natLt,natLe,bop,Region.cast,ComputeDType.eraseDType,
    State.setReg,Broadcast.leftIndex,Broadcast.rightIndex,ready.axes.hidden,ready.expertReg]
  refine ⟨?_,?_⟩
  · intro r c within
    have ri := r.isLt
    have ci : c.val < 640 := within
    have upper : expert*1310720+c.val*2048+r.val < 167772160 := by omega
    exact upper.trans_le hg
  · intro r c within
    have ri := r.isLt
    have ci := c.isLt
    have upper : expert*1310720+(c.val-640)*2048+r.val < 167772160 := by omega
    exact upper.trans_le hu

#axiomsClean packed_column_gate
#axiomsClean packed_column_up
#axiomsClean packed_input_regs
#axiomsClean packed_input_safe
end
end VeriTile.Triton.FP.MoEPacked.OnN

