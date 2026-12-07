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
import bench.support.FP.Lemmas.MoEPacked.NActivation
import bench.support.FP.Lemmas.MoEPacked.NChoice
import bench.support.FP.Lemmas.MoEPacked.NGateLoads
import bench.support.FP.Lemmas.MoEPacked.NGateOriginal
import bench.support.FP.Lemmas.MoEPacked.NGateSplit
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NLayout
import bench.support.FP.Lemmas.MoEPacked.NPackStore
import bench.support.FP.Lemmas.MoEPacked.NPrefix
import bench.support.FP.Lemmas.MoEPacked.NProbability
import bench.support.FP.Lemmas.MoEPacked.NProbabilityWords
import bench.support.FP.Lemmas.MoEPacked.NProjectionInput
import bench.support.FP.Lemmas.MoEPacked.NRouteExecution
import bench.support.FP.Lemmas.MoEPacked.NRouteLoop
import bench.support.FP.Lemmas.MoEPacked.NRouteMemory
import bench.support.FP.Lemmas.MoEPacked.NScore
import bench.support.FP.Lemmas.MoEPacked.NScoreWords
import bench.support.FP.Lemmas.MoEPacked.NSlot
import bench.support.FP.Lemmas.MoEPacked.NSlotScan
import bench.support.FP.Lemmas.MoEPacked.NToken
import bench.support.FP.Lemmas.MoEPacked.NWords
import bench.support.FP.Lemmas.MoEPacked.PackSource
import bench.support.FP.Lemmas.MoEPacked.PrefixSource
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.support.FP.Lemmas.MoERouterBF16.NExpertAlgebra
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
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt (DotOracle DotSupport)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (p32 activationWith matrixScatter matrixScatter_at)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 26000
set_option maxHeartbeats 14000000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices

structure SharedReady (tokens : Nat) (s : State Ext) : Prop where
  axes : Axes tokens s
  x : s.regs .bf16 [tokens,2048] "x"=some (xValues tokens s.mem)

def sharedGate (mem : RegionName→Nat→Cell Ext) (zone : RegionName) : Values Ext .bf16 [2048,512] :=
  fun i=>(mem zone (i.2.1.val*2048+i.1.val)).read .bf16

def sharedDown (mem : RegionName→Nat→Cell Ext) : Values Ext .bf16 [512,2048] :=
  fun i=>(mem "shared_down" (i.2.1.val*512+i.1.val)).read .bf16

def sharedAct (M : Algebra Ext) (dot : DotOracle) (tokens : Nat) (mem : RegionName→Nat→Cell Ext) :
    Values Ext .bf16 [tokens,512] :=
  let g := castDot M dot (xValues tokens mem) (sharedGate mem "shared_gate")
  let u := castDot M dot (xValues tokens mem) (sharedGate mem "shared_up")
  fun i=>activationWith M (g i) (u i)

def sharedDelta (M : Algebra Ext) (dot : DotOracle) (tokens : Nat) (mem : RegionName→Nat→Cell Ext) :
    Values Ext .bf16 [tokens,2048] :=
  castDot M dot (sharedAct M dot tokens mem) (sharedDown mem)

def sharedCalcCode (tokens : Nat) := (sharedCode tokens).take 9

def sharedStoreCode (tokens : Nat) := (sharedCode tokens).drop 9

theorem shared_parts (tokens : Nat) :
    sharedCode tokens=sharedCalcCode tokens++sharedStoreCode tokens := rfl

def sharedCalc (M : Algebra Ext) (dot : DotOracle) (supports : DotSupport M dot)
    (tokens : Nat) (s : State Ext) (ready : SharedReady tokens s) :
    {t : State Ext // run M (sharedCalcCode tokens) s=some t} := by
  unfold DotSupport at supports
  refine ⟨?_,?_⟩
  swap
  simp [sharedCalcCode,sharedCode,originalTemplate,ComputeKernel.surfaceBody,run,step,evalExpr,
    evalComputeOp,evalOp_unfold,Option.bind,Option.map,State.setReg,numeric,bop,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,ready.axes.hidden,ready.x,supports,toFloat,ofFloat,Function.comp_apply]
  rfl

theorem shared_calc_memory (M : Algebra Ext) (dot : DotOracle) (supports : DotSupport M dot)
    (tokens : Nat) (s : State Ext) (ready : SharedReady tokens s) :
    (sharedCalc M dot supports tokens s ready).val.mem=s.mem := rfl

theorem shared_calc_regs (M : Algebra Ext) (dot : DotOracle) (supports : DotSupport M dot)
    (tokens : Nat) (s : State Ext) (ready : SharedReady tokens s) :
    (sharedCalc M dot supports tokens s ready).val.regs .bf16 [tokens,2048] "shared" =
      some (sharedDelta M dot tokens s.mem) := by
  simp [sharedCalc,State.setReg,sharedDelta,sharedAct,sharedGate,sharedDown,castDot,
    MoETopKRenorm.OnN.siluWith,activationWith,toFloat,ofFloat,Function.comp_apply,bop,
    Broadcast.leftIndex,Broadcast.rightIndex] <;> rfl

theorem shared_calc_axes (M : Algebra Ext) (dot : DotOracle) (supports : DotSupport M dot)
    (tokens : Nat) (s : State Ext) (ready : SharedReady tokens s) :
    Axes tokens (sharedCalc M dot supports tokens s ready).val := by
  constructor <;> simp [sharedCalc,State.setReg,ready.axes.tokensAxis,ready.axes.hidden,ready.axes.experts,
    ready.axes.slots,ready.axes.intermediate]

theorem shared_calc_safe (M : Algebra Ext) (dot : DotOracle) (supports : DotSupport M dot)
    (tokens : Nat) (s : State Ext) (ready : SharedReady tokens s)
    (b : RegionName→Nat) (bound : Fits tokens b) :
    Safety.traceSafeList M b (sharedCalcCode tokens) s := by
  unfold DotSupport at supports
  simp [sharedCalcCode,sharedCode,originalTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    Option.bind,Option.map,State.setReg,numeric,bop,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,ready.axes.hidden,ready.x,supports]
  repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i j; have hi := i.isLt; have hj := j.isLt; exact Nat.lt_of_lt_of_le (by omega) bound.sharedGate)
    | (intro i j; have hi := i.isLt; have hj := j.isLt; exact Nat.lt_of_lt_of_le (by omega) bound.sharedUp)
    | (intro i j; have hi := i.isLt; have hj := j.isLt; exact Nat.lt_of_lt_of_le (by omega) bound.sharedDown)

#axiomsClean shared_calc_memory
#axiomsClean shared_calc_regs
#axiomsClean shared_calc_safe
end
end VeriTile.Triton.FP.MoEPacked.OnN

