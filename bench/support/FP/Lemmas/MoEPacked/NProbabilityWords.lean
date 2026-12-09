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
import bench.support.FP.Lemmas.MoEPacked.NChoice
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NProbability
import bench.support.FP.Lemmas.MoEPacked.NRouteExecution
import bench.support.FP.Lemmas.MoEPacked.NRouteMemory
import bench.support.FP.Lemmas.MoEPacked.NScore
import bench.support.FP.Lemmas.MoEPacked.NWords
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
open VeriTile.Triton.FP.MoETopKRenorm.OnN (matrixScatter_frame matrixScatter_at read_word)
noncomputable section
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

theorem constant_scores (rest : Algebra Ext) (tokens : Nat) (s : State Ext)
    (routed : Routed tokens s.mem 6) :
    topValues (profile rest) tokens s.mem=fun _=>Ext.fin (1 / 2) := by
  funext i
  unfold topValues
  rw [routed.score i.1 i.2.1.val i.2.1.isLt,read_word]
  exact (back_load _).trans (near24 1 (-1) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num))

theorem weight_word (rest : Algebra Ext) (tokens : Nat) (s : State Ext)
    (routed : Routed tokens s.mem 6) (i : TileIndex [tokens,6]) :
    allWeights (profile rest) tokens s.mem i=routeWeight := by
  have total : back.reduceSum p32 (shape:=[tokens,6]) 1 Bool.true (fun _ => Ext.fin (1 / 2))
      (i.1,0,PUnit.unit) = Ext.fin (∑ _k : Fin 6, (1 / 2 : ℝ)) :=
    sum_row _ _ _ fun _ => rfl
  have positive : (∑ _k : Fin 6, (1 / 2 : ℝ)) + 0.00000000000000000001 ≠ 0 := by
    simp; norm_num
  unfold allWeights scaledWeight normalizeTop
  rw [constant_scores rest tokens s routed]
  simp only [total, back_literal, back_add, back_div _ _ positive, back_mul]
  rfl

#axiomsClean weight_word
end
end VeriTile.Triton.FP.MoEPacked.OnN

namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext nearestIn)
open VeriTile.Bench.RoundedExt.Single
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (matrixScatter_frame matrixScatter_at read_word)
noncomputable section
set_option linter.unusedVariables false
set_option maxHeartbeats 4000000

theorem probability_written (rest : Algebra Ext) (tokens : Nat) (s : State Ext)
    (routed : Routed tokens s.mem 6) (token : Fin tokens) (slot : Fin 6) :
    (probabilityState (profile rest) tokens s).mem "route_prob" (token.val*6+slot.val) =
      Cell.mk .real routeWeight := by
  rw [probability_memory,matrixScatter_frame _ _ _ (by decide : ("route_prob" : RegionName)≠"out")]
  rw [matrixScatter_at]
  rw [weight_word rest tokens s routed]

theorem probability_zero_written (rest : Algebra Ext) (tokens : Nat) (s : State Ext)
    (token : Fin tokens) (lane : Fin 2048) :
    (probabilityState (profile rest) tokens s).mem "out" (token.val*2048+lane.val) =
      Cell.mk .bf16 (value16 zero16) := by
  rw [probability_memory,matrixScatter_at]
  simp only [zeroTile]
  rw [back_literal_none, nearestIn_zero, back_cast16, nearestIn_zero]

#axiomsClean probability_written
#axiomsClean probability_zero_written
end
end VeriTile.Triton.FP.MoEPacked.OnN

