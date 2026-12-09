import bench.support.FP.KernelReplay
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
import bench.support.FP.Lemmas.MoEPacked.NDown
import bench.support.FP.Lemmas.MoEPacked.NDownWords
import bench.support.FP.Lemmas.MoEPacked.NGateLoads
import bench.support.FP.Lemmas.MoEPacked.NGateOriginal
import bench.support.FP.Lemmas.MoEPacked.NGateSplit
import bench.support.FP.Lemmas.MoEPacked.NGateWords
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
import bench.support.FP.Lemmas.MoEPacked.NShared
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
open VeriTile.Bench.RoundedExt (Ext nearestIn)
open VeriTile.Bench.RoundedExt.Single
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile p32 singleWord activationWith matrixScatter read_word)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (dot16 dot16_zero single_fin activation_pair)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 24000
set_option maxHeartbeats 600000
set_option linter.unusedSimpArgs false
attribute [local irreducible] TileShape.allIndices

theorem shared_store_trace (M : Algebra Ext) (tokens : Nat)
    (s : State Ext) (axes : Axes tokens s) (y : Values Ext .bf16 [tokens,2048])
    (given : s.regs .bf16 [tokens,2048] "shared"=some y)
    (b : RegionName→Nat) (ho : tokens*2048≤b "out") :
    Trace M b (sharedStoreCode tokens) s (writeOutput M tokens y s) := by
  constructor
  · simp [sharedStoreCode,sharedCode,originalTemplate,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,
      evalOp_unfold,Option.bind,Option.map,State.setReg,numeric,bop,ComputeDType.eraseDType,Region.cast,
      Broadcast.leftIndex,Broadcast.rightIndex,axes.tokensAxis,axes.hidden,given,writeOutput,outputTile,addOutput,
      matrixScatter,store,State.scatter_regs,p32,toFloat,ofFloat,Function.comp_apply] <;> rfl
  · simp [sharedStoreCode,sharedCode,originalTemplate,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
      Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,Safety.safeMask,Safety.addressSafe,
      Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,Option.map,State.setReg,
      numeric,bop,ComputeDType.eraseDType,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,
      axes.tokensAxis,axes.hidden,given]
    constructor
    · intro i j
      have ih := i.isLt
      have jh := j.isLt
      exact Nat.lt_of_lt_of_le (by omega) ho
    · split <;> trivial

theorem shared_gate_zero (rest : Algebra Ext) (tokens : Nat) (mem : RegionName→Nat→Cell Ext)
    (sample : SampleMemory mem) (region : RegionName)
    (zeros : ∀ o, mem region o=Cell.mk .bf16 (value16 zero16)) (row : Fin tokens) (col : Fin 512) :
    castDot (profile rest) (dot16 rest) (xValues tokens mem) (sharedGate mem region) (row,col,PUnit.unit)=value16 zero16 := by
  have h := dot16_zero rest (xValues tokens mem) (sharedGate mem region) row col
    (fun t => if t.val=0 then 1 else 0) (fun _ => 0)
    (fun t => (x_lane mem sample row t).trans (single_fin 1 _))
    (fun t => by simp [sharedGate, zeros, read_word])
    (fun _ => mul_zero _)
  show back.cast none .fp32 .bf16 (dot16 rest (xValues tokens mem) (sharedGate mem region) (row,col,PUnit.unit)) = _
  rw [h, back_cast16, nearestIn_zero]

theorem shared_delta_zero (rest : Algebra Ext) (tokens : Nat) (mem : RegionName→Nat→Cell Ext)
    (sample : SampleMemory mem) (row : Fin tokens) :
    sharedDelta (profile rest) (dot16 rest) tokens mem (row,0,PUnit.unit)=value16 zero16 := by
  have az : activationWith (profile rest) (Ext.fin 0) (Ext.fin 0) = Ext.fin 0 := by
    have := activation_pair rest False
    simp only [if_false] at this
    exact this
  have activated (j : Fin 512) : sharedAct (profile rest) (dot16 rest) tokens mem (row,j,PUnit.unit)=Ext.fin 0 := by
    have gate := shared_gate_zero rest tokens mem sample "shared_gate" sample.sharedGate row j
    have up := shared_gate_zero rest tokens mem sample "shared_up" sample.sharedUp row j
    exact (congrArg₂ (activationWith (profile rest)) gate up).trans az
  have zeroDown (j : Fin 512) : sharedDown mem (j,0,PUnit.unit)=Ext.fin 0 := by
    simp [sharedDown,sample.sharedDown,read_word]
  have raw := dot16_zero rest (sharedAct (profile rest) (dot16 rest) tokens mem) (sharedDown mem) row (0:Fin 2048)
    (fun _ => 0) (fun _ => 0) activated zeroDown (fun _ => mul_zero _)
  show back.cast none .fp32 .bf16 (dot16 rest (sharedAct (profile rest) (dot16 rest) tokens mem) (sharedDown mem)
    (row,0,PUnit.unit)) = _
  rw [raw, back_cast16, nearestIn_zero]

theorem shared_trace (rest : Algebra Ext) (packed : Bool) (tokens : Nat) (present : 0<tokens)
    (b : RegionName→Nat) (valid : Fits tokens b) (s : State Ext) (ready : SharedReady tokens s)
    (sample : SampleMemory s.mem) (observed : s.mem "out" 0=Cell.mk .bf16 (value16 (resultWord packed))) :
    ∃ t, Trace (profile rest) b (sharedCode tokens) s t ∧
      t.mem "out" 0=Cell.mk .bf16 (value16 (resultWord packed)) := by
  inline_lets =>
    let M := profile rest
    let dot := fun {m k n} => @dot16 rest m k n
    have support := MoETopKRenorm.OnN.dot16_available rest
    let state := sharedCalc M dot support tokens s ready
    let deltas := sharedDelta M dot tokens s.mem
    have first : Trace M b (sharedCalcCode tokens) s state.val := ⟨state.property,
      shared_calc_safe M dot support tokens s ready b valid⟩
    have axes := shared_calc_axes M dot support tokens s ready
    have result := shared_calc_regs M dot support tokens s ready
    have last := shared_store_trace M tokens state.val axes deltas result b valid.out
    refine ⟨writeOutput M tokens deltas state.val,?_,?_⟩
    · rw [shared_parts]
      exact first.concat last
    · let row : Fin tokens := ⟨0,present⟩
      have written : (writeOutput M tokens deltas state.val).mem "out" 0 =
          Cell.mk .bf16 (addOutput M (outputTile tokens state.val.mem (row,(0:Fin 2048),PUnit.unit))
            (deltas (row,(0:Fin 2048),PUnit.unit))) :=
        output_readback M tokens deltas state.val row (0:Fin 2048)
      have old : outputTile tokens state.val.mem (row,(0:Fin 2048),PUnit.unit)=
          value16 (resultWord packed) := by
        change (state.val.mem "out" 0).read .bf16=_
        rw [shared_calc_memory M dot support tokens s ready,observed,read_word]
      have update : deltas (row,(0:Fin 2048),PUnit.unit)=value16 zero16 :=
        shared_delta_zero rest tokens s.mem sample row
      have keep : addOutput M (value16 (resultWord packed)) (value16 zero16)=value16 (resultWord packed) :=
        exact_accum rest packed 1
      exact written.trans (congrArg (Cell.mk .bf16) ((congrArg₂ (addOutput M) old update).trans keep))

#axiomsClean shared_trace
end
end VeriTile.Triton.FP.MoEPacked.OnN

