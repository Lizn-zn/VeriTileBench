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
import bench.support.FP.Lemmas.MoEPacked.NGateLoads
import bench.support.FP.Lemmas.MoEPacked.NGateOriginal
import bench.support.FP.Lemmas.MoEPacked.NGateSplit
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
open VeriTile.Bench.RoundedExt (Ext nearestIn)
open VeriTile.Bench.RoundedExt.Single
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (singleWord read_word activationValue activation_pair single_fin
  choose_fin keep_choice dot16 dot16_first)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 21000
set_option maxHeartbeats 7200000

def expertGateWord (isUp : Bool) := if isUp then big16 else tiny16

def expertGateRegion (isUp : Bool) : RegionName := if isUp then "up" else "gate"

theorem columns_agree (isUp : Bool) (mem : RegionName→Nat→Cell Ext) (expert : Nat)
    (inLane : Fin 2048) (outLane : Fin 640) :
    packedGateMatrix mem expert (inLane,packedColumn (if isUp then 1 else 0) outLane,PUnit.unit) =
      gateMatrix mem (expertGateRegion isUp) expert (inLane,outLane,PUnit.unit) := by
  cases isUp
  · exact packed_column_gate mem expert inLane outLane
  · exact packed_column_up mem expert inLane outLane

theorem gate_column_sparse (mem : RegionName→Nat→Cell Ext)
    (sample : SampleMemory mem) (isUp : Bool) (expert : Nat) (inLane : Fin 2048) (outLane : Fin 640) :
    gateMatrix mem (expertGateRegion isUp) expert (inLane,outLane,PUnit.unit) =
      Ext.fin (if inLane.val=0 then (if expert=0 ∧ outLane.val=0 then 1 else 0) else 0) := by
  have index : (expert*1310720+outLane.val*2048+inLane.val=0) ↔ (expert=0 ∧ outLane.val=0) ∧ inLane.val=0 := by
    omega
  have word : ∀ off, mem (expertGateRegion isUp) off = Cell.mk .bf16 (value16 (singleWord one16 off)) := by
    cases isUp
    · simpa [expertGateRegion] using sample.gate
    · simpa [expertGateRegion] using sample.up
  simp only [gateMatrix, word, read_word, singleWord, index]
  by_cases a : expert=0 ∧ outLane.val=0 <;> by_cases b : inLane.val=0 <;>
    simp only [a, b, and_true, and_false, true_and, false_and, if_true, if_false, not_false_eq_true] <;> rfl

theorem cast_gate_column (rest : Algebra Ext) (tokens width expert : Nat) (isUp : Bool)
    (mem : RegionName→Nat→Cell Ext) (sample : SampleMemory mem)
    (weights : Values Ext .bf16 [2048,width]) (r : Fin tokens) (c : Fin width) (out : Fin 640)
    (column : ∀ j : Fin 2048, weights (j,c,PUnit.unit) =
      gateMatrix mem (expertGateRegion isUp) expert (j,out,PUnit.unit)) :
    castDot (profile rest) (dot16 rest) (xValues tokens mem) weights (r,c,PUnit.unit) =
      value16 (if expert=0 ∧ out.val=0 then expertGateWord isUp else zero16) := by
  have h := dot16_first (k := 2047) rest (xValues tokens mem) weights r c
    (fun t => if t.val=0 then 1 else 0)
    (fun t => if t.val=0 then (if expert=0 ∧ out.val=0 then 1 else 0) else 0)
    (fun t => (x_lane mem sample r t).trans (single_fin 1 _))
    (fun t => (column t).trans (gate_column_sparse mem sample isUp expert t out))
    (by simp only [Fin.val_zero, if_true, one_mul]; exact keep_choice f24 _ 1 one24)
    (fun t => by simp [Fin.succ_ne_zero])
  simp only [Fin.val_zero, if_true, one_mul] at h
  show back.cast none .fp32 .bf16 (dot16 rest (xValues tokens mem) weights (r,c,PUnit.unit)) = _
  rw [h, back_cast16, keep_choice f8 _ 1 one8]
  by_cases a : expert=0 ∧ out.val=0 <;> cases isUp <;>
    simp only [a, if_true, if_false, expertGateWord, Bool.false_eq_true] <;> rfl

theorem gate_separate_word (rest : Algebra Ext) (tokens expert : Nat) (isUp : Bool)
    (mem : RegionName→Nat→Cell Ext) (sample : SampleMemory mem) (r : Fin tokens) (c : Fin 640) :
    castDot (profile rest) (dot16 rest) (xValues tokens mem) (gateMatrix mem (expertGateRegion isUp) expert)
      (r,c,PUnit.unit) = value16 (if expert=0 ∧ c.val=0 then expertGateWord isUp else zero16) :=
  cast_gate_column rest tokens 640 expert isUp mem sample _ r c c (fun _=>rfl)

theorem gate_combined_word (rest : Algebra Ext) (tokens expert : Nat) (isUp : Bool)
    (mem : RegionName→Nat→Cell Ext) (sample : SampleMemory mem) (r : Fin tokens) (c : Fin 640) :
    choosePart tokens (if isUp then 1 else 0)
      (castDot (profile rest) (dot16 rest) (xValues tokens mem) (packedGateMatrix mem expert)) (r,c,PUnit.unit) =
      value16 (if expert=0 ∧ c.val=0 then expertGateWord isUp else zero16) := by
  rw [selected_gate_word]
  exact cast_gate_column rest tokens 1280 expert isUp mem sample _ r _ c
    (fun j=>columns_agree isUp mem expert j c)

theorem both_activations_same (rest : Algebra Ext) (expert : Nat) (col : Fin 640) :
    activationValue rest
      (value16 (if expert=0 ∧ col.val=0 then tiny16 else zero16))
      (value16 (if expert=0 ∧ col.val=0 then big16 else zero16)) =
    value16 (singleWord (if expert=0 then half16 else zero16) col.val) := by
  have h := activation_pair rest (expert=0 ∧ col.val=0)
  simp only [value16, tiny16, big16, one16, zero16, choose_fin]
  rw [h]
  by_cases a : expert=0 <;> by_cases b : col.val=0 <;> simp [a, b, singleWord, half16]

#axiomsClean gate_separate_word
#axiomsClean gate_combined_word
#axiomsClean both_activations_same
end
end VeriTile.Triton.FP.MoEPacked.OnN

