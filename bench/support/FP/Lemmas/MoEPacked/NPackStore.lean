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
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NProbability
import bench.support.FP.Lemmas.MoEPacked.NSlot
import bench.support.FP.Lemmas.MoEPacked.NSlotScan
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
set_option maxHeartbeats 7800000
set_option linter.unusedSimpArgs false

def resetCount (s : State Ext) : State Ext :=
  s.setReg "count" .nat [] (fun _=>0)

theorem initial_count (M : Algebra Ext) (tokens : Nat) (s : State Ext) :
    run M (packInit tokens) s=some (resetCount s) := by
  simp [packInit,packCode,expertBody,originalTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,resetCount]

theorem initial_safe (M : Algebra Ext) (tokens : Nat) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList M b (packInit tokens) s := by
  simp [packInit,packCode,expertBody,originalTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind]

def emptyWeight (M : Algebra Ext) := M.literal (some .fp32) .real 0.0

def resetSelect (M : Algebra Ext) (s : State Ext) : State Ext :=
  (s.setReg "active" .bool [] (fun _=>Bool.false)).setReg "weight" .real [] (fun _=>emptyWeight M)

theorem initial_select (M : Algebra Ext) (tokens : Nat) (s : State Ext) :
    run M (tokenInit tokens) s=some (resetSelect M s) := by
  simp [tokenInit,tokenCode,packCode,expertBody,originalTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,resetSelect,emptyWeight]
  all_goals rfl

theorem select_safe (M : Algebra Ext) (tokens : Nat) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList M b (tokenInit tokens) s := by
  simp [tokenInit,tokenCode,packCode,expertBody,originalTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind]

def appendPacked (s : State Ext) (count token : Nat) (active : Bool) (weight : Ext) : State Ext :=
  if active then
    let tokens := s.write "packed_token" count (Cell.mk .nat token)
    let weights := tokens.write "packed_weight" count (Cell.mk .real weight)
    weights.setReg "count" .nat [] (fun _=>count+1)
  else s

theorem run_append_packed (M : Algebra Ext) (tokens token expert count : Nat)
    (active : Bool) (weight : Ext) (s : State Ext)
    (ready : SelectRegisters token expert active weight s)
    (current : s.regs .nat [] "count"=some (fun _=>count)) :
    run M (packWrite tokens) s=some (appendPacked s count token active weight) := by
  cases active <;>
    simp [packWrite,tokenCode,packCode,expertBody,originalTemplate,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,numeric,bop,Region.cast,
      State.setReg,State.write,store,TileShape.allIndices,State.scatter_regs,ready.activeReg,ComputeDType.eraseDType,
      ready.tokenReg,ready.weightReg,current,appendPacked]
  rfl

theorem append_packed_safe (M : Algebra Ext) (tokens token expert count : Nat)
    (active : Bool) (weight : Ext) (s : State Ext)
    (ready : SelectRegisters token expert active weight s)
    (current : s.regs .nat [] "count"=some (fun _=>count))
    (b : RegionName→Nat) (ht : active = Bool.true → count<b "packed_token")
    (hw : active = Bool.true → count<b "packed_weight") :
    Safety.traceSafeList M b (packWrite tokens) s := by
  cases active <;>
    simp [packWrite,tokenCode,packCode,expertBody,originalTemplate,ComputeKernel.surfaceBody,
      Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
      Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,
      evalComputeOp,evalOp_unfold,Option.bind,numeric,bop,Region.cast,State.setReg,store,
      TileShape.allIndices,State.scatter_regs,State.write,ComputeDType.eraseDType,ready.activeReg,ready.tokenReg,ready.weightReg,current]
  simpa using And.intro (ht rfl) (hw rfl)

#axiomsClean initial_count
#axiomsClean initial_select
#axiomsClean run_append_packed
#axiomsClean append_packed_safe
end
end VeriTile.Triton.FP.MoEPacked.OnN

