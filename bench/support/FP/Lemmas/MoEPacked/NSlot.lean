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
import bench.support.FP.Lemmas.MoEPacked.PackSource
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NExpertModel
import bench.support.FP.Lemmas.MoERouterBF16.NExpertValues
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (read_word)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 23000
set_option maxHeartbeats 7500000
set_option linter.unusedSimpArgs false

structure SelectRegisters (token expert : Nat) (active : Bool) (weight : Ext) (s : State Ext) : Prop where
  tokenReg : s.regs .nat [] "token"=some (fun _=>token)
  expertReg : s.regs .nat [] "expert"=some (fun _=>expert)
  activeReg : s.regs .bool [] "active"=some (fun _=>active)
  weightReg : s.regs .real [] "weight"=some (fun _=>weight)

def chooseSlot (M : Algebra Ext) (tokens token expert slot : Nat) (active : Bool) (weight word : Ext)
    (s : State Ext) (registers : SelectRegisters token expert active weight s)
    (index : s.mem "route_index" (token*6+slot)=Cell.mk .nat slot)
    (prob : s.mem "route_prob" (token*6+slot)=Cell.mk .real word) :
    {t : State Ext // run M (packingSlot tokens) (s.setReg "slot" .nat [] (fun _=>slot))=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [packingSlot,tokenCode,packCode,expertBody,originalTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,numeric,numericEq,bop,Region.cast,
    ComputeDType.eraseDType,State.setReg,registers.tokenReg,registers.expertReg,registers.activeReg,
    registers.weightReg,index,prob,read_word]
  rfl

theorem slot_registers (M : Algebra Ext) (tokens token expert slot : Nat) (active : Bool)
    (weight word : Ext) (s : State Ext) (registers : SelectRegisters token expert active weight s)
    (index : s.mem "route_index" (token*6+slot)=Cell.mk .nat slot)
    (prob : s.mem "route_prob" (token*6+slot)=Cell.mk .real word) :
    SelectRegisters token expert (active || decide (slot=expert))
      (if slot=expert then M.fp32Load word else weight)
      (chooseSlot M tokens token expert slot active weight word s registers index prob).val := by
  constructor <;> simp [chooseSlot,State.setReg,registers.tokenReg,registers.expertReg,ofFloat,toFloat,
    Broadcast.leftIndex,Broadcast.rightIndex,bop,numericEq] <;> rfl

theorem slot_memory (M : Algebra Ext) (tokens token expert slot : Nat) (active : Bool)
    (weight word : Ext) (s : State Ext) (registers : SelectRegisters token expert active weight s)
    (index : s.mem "route_index" (token*6+slot)=Cell.mk .nat slot)
    (prob : s.mem "route_prob" (token*6+slot)=Cell.mk .real word) :
    (chooseSlot M tokens token expert slot active weight word s registers index prob).val.mem=s.mem := rfl

theorem slot_safe (M : Algebra Ext) (tokens token expert slot : Nat) (active : Bool)
    (weight word : Ext) (s : State Ext) (registers : SelectRegisters token expert active weight s)
    (index : s.mem "route_index" (token*6+slot)=Cell.mk .nat slot)
    (prob : s.mem "route_prob" (token*6+slot)=Cell.mk .real word)
    (tokenFits : token<tokens) (slotFits : slot<6)
    (b : RegionName→Nat) (hi : tokens*6≤b "route_index") (hp : tokens*6≤b "route_prob") :
    Safety.traceSafeList M b (packingSlot tokens) (s.setReg "slot" .nat [] (fun _=>slot)) := by
  simp [packingSlot,tokenCode,packCode,expertBody,originalTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,
    evalComputeOp,evalOp_unfold,Option.bind,numeric,numericEq,bop,Region.cast,ComputeDType.eraseDType,
    State.setReg,registers.tokenReg,registers.expertReg,registers.activeReg,registers.weightReg,index,prob,read_word]
  exact ⟨Nat.lt_of_lt_of_le (by omega) hi,Nat.lt_of_lt_of_le (by omega) hp⟩

#axiomsClean slot_registers
#axiomsClean slot_memory
#axiomsClean slot_safe
end
end VeriTile.Triton.FP.MoEPacked.OnN

