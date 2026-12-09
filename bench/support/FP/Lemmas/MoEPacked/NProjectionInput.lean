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
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NPackStore
import bench.support.FP.Lemmas.MoEPacked.NProbability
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
open VeriTile.Triton.FP.MoETopKRenorm.OnN (read_word)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 23000
set_option maxHeartbeats 8800000
set_option linter.unusedSimpArgs false

def projectionInput (tokens : Nat) := (projectionCode Bool.false tokens tokens).take 4

def projectionTail (packed : Bool) (tokens : Nat) := (projectionCode packed tokens tokens).drop 4

def loadedWeights (M : Algebra Ext) (tokens : Nat) (word : Ext) : Values Ext .real [tokens,1] :=
  fun _=>M.fp32Load word

def projectionSetup (M : Algebra Ext) (tokens : Nat) (word : Ext) (s : State Ext) : State Ext :=
  let rows := s.setReg "rr" .nat [tokens] (fun i=>i.1.val)
  let tokensReg := rows.setReg "tokens" .nat [tokens] (fun i=>i.1.val)
  let loaded := tokensReg.setReg "weight" .real [tokens,1] (loadedWeights M tokens word)
  loaded.setReg "xin" .bf16 [tokens,2048] (xValues tokens s.mem)

theorem projection_input_run (M : Algebra Ext) (tokens : Nat) (word : Ext)
    (s : State Ext) (ready : Axes tokens s) (packed : PackedCells tokens word s.mem) :
    run M (projectionInput tokens) s=some (projectionSetup M tokens word s) := by
  have loadedIndex (j : Fin tokens) : (s.mem "packed_token" j.val).read .nat=j.val := by
    rw [packed.index j.val j.isLt,read_word]
  have loadedWord (j : Fin tokens) : (s.mem "packed_weight" j.val).read .real=word := by
    rw [packed.weight j.val j.isLt,read_word]
  simp [projectionInput,projectionCode,branchBody,expertBody,originalTemplate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,Option.map,numeric,bop,Region.cast,ComputeDType.eraseDType,
    State.setReg,Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,TileShape.axisDim,
    ready.hidden,projectionSetup,loadedWeights,xValues,
    loadedIndex,loadedWord]
  rfl

theorem projection_input_safe (M : Algebra Ext) (tokens : Nat) (word : Ext)
    (b : RegionName→Nat) (ht : tokens≤b "packed_token") (hw : tokens≤b "packed_weight")
    (hx : tokens*2048≤b "x") (s : State Ext) (ready : Axes tokens s)
    (packed : PackedCells tokens word s.mem) :
    Safety.traceSafeList M b (projectionInput tokens) s := by
  have loadedIndex (j : Fin tokens) : (s.mem "packed_token" j.val).read .nat=j.val := by
    rw [packed.index j.val j.isLt,read_word]
  simp [projectionInput,projectionCode,branchBody,expertBody,originalTemplate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    Option.bind,Option.map,numeric,bop,Region.cast,ComputeDType.eraseDType,State.setReg,
    Broadcast.leftIndex,Broadcast.rightIndex,TileShape.dropInsertedIndex,TileShape.axisDim,ready.hidden,loadedIndex]
  refine ⟨?_,?_,?_⟩
  · intro i
    exact lt_of_lt_of_le i.isLt ht
  · intro offsets exactOffsets i _
    cases Option.some.inj exactOffsets
    exact lt_of_lt_of_le i.isLt hw
  · intro i j
    have h := i.isLt
    have q := j.isLt
    exact Nat.lt_of_lt_of_le (by omega) hx

theorem projection_input_trace (M : Algebra Ext) (tokens : Nat) (word : Ext)
    (b : RegionName→Nat) (ht : tokens≤b "packed_token") (hw : tokens≤b "packed_weight")
    (hx : tokens*2048≤b "x") (s : State Ext) (ready : Axes tokens s)
    (packed : PackedCells tokens word s.mem) : Trace M b (projectionInput tokens) s (projectionSetup M tokens word s) :=
  ⟨projection_input_run M tokens word s ready packed, projection_input_safe M tokens word b ht hw hx s ready packed⟩

#axiomsClean projection_input_trace
end
end VeriTile.Triton.FP.MoEPacked.OnN

namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (read_word)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 23000
set_option maxHeartbeats 8800000
set_option linter.unusedSimpArgs false

theorem same_gather (packed : Bool) (tokens : Nat) :
    projectionCode packed tokens tokens = projectionInput tokens ++ projectionTail packed tokens := by
  cases packed <;> rfl

#axiomsClean same_gather
end
end VeriTile.Triton.FP.MoEPacked.OnN

