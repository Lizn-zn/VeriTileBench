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
import bench.support.FP.Lemmas.MoEPacked.NDown
import bench.support.FP.Lemmas.MoEPacked.NGateLoads
import bench.support.FP.Lemmas.MoEPacked.NGateOriginal
import bench.support.FP.Lemmas.MoEPacked.NGateSplit
import bench.support.FP.Lemmas.MoEPacked.NGateWords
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
open VeriTile.Triton.FP.MoETopKRenorm.OnN (singleWord read_word single_fin unit dot16 dot16_first)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 23000
set_option maxHeartbeats 10000000

/-- The activation of expert 0 in column 0 as the down projection reads it:
scaled by the weight first in the candidate. -/
def actReal (packed : Bool) (expert : Nat) : ℝ :=
  if expert=0 then (if packed then 11 / 32 else unit) else 0

def downReal (expert : Nat) : ℝ := if expert=0 then 179 / 128 else 0

def actSeed (packed : Bool) (expert : Nat) : Ext := Ext.fin (actReal packed expert)

def downSeed (expert : Nat) : Ext := Ext.fin (downReal expert)

def resultWord (packed : Bool) := if packed then candidateResult else originalResult

def beforeExpert (packed : Bool) (expert : Nat) :=
  if expert=0 then zero16 else resultWord packed

theorem exact_scale (rest : Algebra Ext) (a : Ext) :
    scaledLane (profile rest) (value16 a) (value32 packedWeight)=value16 (weightActivation a) := rfl

theorem kept_weight (rest : Algebra Ext) :
    (profile rest).fp32Load (value32 packedWeight)=value32 packedWeight := reload_weight

theorem activation_weighted_word (rest : Algebra Ext) (tokens expert : Nat)
    (data : Values Ext .bf16 [tokens,640]) (w : Values Ext .real [tokens,1])
    (r : Fin tokens) (c : Fin 640)
    (actual : data (r,c,PUnit.unit)=value16 (singleWord (if expert=0 then half16 else zero16) c.val))
    (weight : w (r,0,PUnit.unit)=value32 packedWeight) :
    weightedTile (profile rest) tokens data w (r,c,PUnit.unit)=
      value16 (singleWord (actSeed Bool.true expert) c.val) := by
  unfold weightedTile
  rw [actual,weight,exact_scale]
  by_cases active : expert=0 <;> by_cases nonzero : c.val=0
  · simp only [active, nonzero, if_true, singleWord, actSeed, actReal, value16]; exact early_scale
  · simp only [active, nonzero, if_true, if_false, singleWord, value16]; exact no_contribution
  · simp only [active, nonzero, if_true, if_false, singleWord, actSeed, actReal, value16]; exact no_contribution
  · simp only [active, nonzero, if_false, singleWord, value16]; exact no_contribution

/-- The activation lanes the original sees are the unscaled ones. -/
theorem original_seed (expert : Nat) (c : Fin 640) :
    singleWord (if expert=0 then half16 else zero16) c.val = singleWord (actSeed Bool.false expert) c.val := by
  by_cases active : expert=0 <;> simp [active, actSeed, actReal, half16, zero16]

theorem down_lane_word (mem : RegionName→Nat→Cell Ext)
    (sample : SampleMemory mem) (expert : Nat) (j : Fin 640) :
    downMatrix mem expert (j,0,PUnit.unit)=value16 (singleWord (downSeed expert) j.val) := by
  have coincide : expert*1310720+j.val=0 ↔ expert=0 ∧ j.val=0 := by omega
  simp only [downMatrix,show ((0:Fin 2048).val)=0 from rfl,Nat.zero_mul,Nat.add_zero,
    sample.down,read_word,singleWord,coincide,downSeed,downReal]
  by_cases a : expert=0 <;> by_cases b : j.val=0 <;>
    simp only [a, b, and_true, and_false, true_and, false_and, if_true, if_false, not_false_eq_true] <;> rfl

theorem product_rep (packed : Bool) (expert : Nat) :
    nearestIn f24 (actReal packed expert * downReal expert) = Ext.fin (actReal packed expert * downReal expert) := by
  by_cases active : expert=0
  · cases packed
    · simp only [actReal, downReal, active, if_true, Bool.false_eq_true, if_false]
      exact near24 33473 (-15) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [unit])
    · simp only [actReal, downReal, active, if_true]
      exact near24 1969 (-12) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · simp only [actReal, downReal, active, if_false, mul_zero]; exact nearestIn_zero _

theorem raw_down_word (rest : Algebra Ext) (packed : Bool) (tokens expert : Nat)
    (mem : RegionName→Nat→Cell Ext) (sample : SampleMemory mem)
    (act : Values Ext .bf16 [tokens,640]) (row : Fin tokens)
    (word : ∀ lane : Fin 640, act (row,lane,PUnit.unit)=value16 (singleWord (actSeed packed expert) lane.val)) :
    castDot (profile rest) (dot16 rest) act (downMatrix mem expert) (row,0,PUnit.unit) =
      nearestIn f8 (actReal packed expert * downReal expert) := by
  have h := dot16_first (k := 639) rest act (downMatrix mem expert) row (0:Fin 2048)
    (fun t => if t.val=0 then actReal packed expert else 0) (fun t => if t.val=0 then downReal expert else 0)
    (fun t => (word t).trans (single_fin _ _))
    (fun t => (down_lane_word mem sample expert t).trans (single_fin _ _))
    (by simp only [Fin.val_zero, if_true]; exact product_rep packed expert)
    (fun t => by simp [Fin.succ_ne_zero])
  simp only [Fin.val_zero, if_true] at h
  show back.cast none .fp32 .bf16 (dot16 rest act (downMatrix mem expert) (row,0,PUnit.unit)) = _
  rw [h, back_cast16]

theorem expert_contribution_word (rest : Algebra Ext) (packed : Bool) (tokens expert : Nat)
    (s : State Ext) (sample : SampleMemory s.mem)
    (act : Values Ext .bf16 [tokens,640]) (w : Values Ext .real [tokens,1]) (row : Fin tokens)
    (word : ∀ lane : Fin 640, act (row,lane,PUnit.unit)=value16 (singleWord (actSeed packed expert) lane.val))
    (weight : w (row,0,PUnit.unit)=value32 packedWeight) :
    downContribution (profile rest) (dot16 rest) packed tokens expert act w s (row,0,PUnit.unit) =
      value16 (if expert=0 then resultWord packed else zero16) := by
  have raw := raw_down_word rest packed tokens expert s.mem sample act row word
  cases packed
  · change scaledLane (profile rest) (castDot (profile rest) (dot16 rest) act (downMatrix s.mem expert) (row,0,PUnit.unit))
      (w (row,0,PUnit.unit))=_
    rw [raw,weight,exact_scale]
    by_cases active : expert=0
    · simp only [actReal, downReal, active, if_true, Bool.false_eq_true, if_false, resultWord, value16]
      rw [projected_original]; exact late_weight
    · simp only [actReal, downReal, active, if_false, mul_zero, value16]
      rw [nearestIn_zero]; exact no_contribution
  · change castDot (profile rest) (dot16 rest) act (downMatrix s.mem expert) (row,0,PUnit.unit)=_
    rw [raw]
    by_cases active : expert=0
    · simp only [actReal, downReal, active, if_true, resultWord, value16]
      exact projected_candidate
    · simp only [actReal, downReal, active, if_false, mul_zero, value16]
      exact nearestIn_zero _

theorem exact_accum (rest : Algebra Ext) (packed : Bool) (expert : Nat) :
    addOutput (profile rest) (value16 (beforeExpert packed expert))
      (value16 (if expert=0 then resultWord packed else zero16)) =
      value16 (beforeExpert packed (expert+1)) := by
  have result : ∃ y, resultWord packed = Ext.fin y ∧ nearestIn f8 y = Ext.fin y := by
    cases packed
    · exact ⟨247/512, rfl, near8 247 (-9) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)⟩
    · exact ⟨123/256, rfl, near8 123 (-8) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)⟩
  obtain ⟨y, hy, ry⟩ := result
  show back.cast none .bf16 .bf16 (back.binary p32 .bf16 .add _ _) = _
  by_cases active : expert=0
  · simp only [beforeExpert, active, if_true, value16, zero16, hy, show (0:Nat)+1≠0 by omega, if_false]
    rw [back_add16s, zero_add, ry, back_cast16, ry]
  · simp only [beforeExpert, active, if_false, value16, zero16, hy, show expert+1≠0 by omega]
    rw [back_add16s, add_zero, ry, back_cast16, ry]

#axiomsClean expert_contribution_word
#axiomsClean exact_accum
end
end VeriTile.Triton.FP.MoEPacked.OnN

