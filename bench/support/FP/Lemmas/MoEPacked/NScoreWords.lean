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
import bench.support.FP.Lemmas.MoEPacked.NScore
import bench.support.FP.Lemmas.MoEPacked.NWords
import bench.support.FP.Lemmas.MoEPacked.PrefixSource
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.support.FP.Lemmas.MoERouterBF16.NExpertModel
import bench.support.FP.Lemmas.MoERouterBF16.NExpertValues
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.MoERouterBF16.NScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext nearestIn)
open VeriTile.Bench.RoundedExt.Single
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (singleWord routeWord sigmoid_zero dot16 dot16_zero)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 22000
set_option maxHeartbeats 10000000

theorem score_word (rest : Algebra Ext) (tokens : Nat) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (row : Fin tokens) (col : Fin 128) :
    scores rest tokens mem (row,col,PUnit.unit)=value32 half32 := by
  have product : dot16 rest (fun i=>(profile rest).cast p32 .bf16 .bf16 (xValues tokens mem i))
      (fun i=>(profile rest).cast p32 .bf16 .bf16 (routerValues mem i)) (row,col,PUnit.unit) = Ext.fin 0 :=
    dot16_zero rest _ _ row col (fun t => if t.val=0 then 1 else 0) (fun _ => 0)
      (fun t => by
        show back.cast p32 .bf16 .bf16 (xValues tokens mem (row,t,PUnit.unit)) = _
        rw [x_lane mem sample row t]
        by_cases h : t.val=0
        · simp only [value16, singleWord, one16, h, if_true]; rw [back_cast16s, one8]
        · simp only [value16, singleWord, zero16, h, if_false]; rw [back_cast16s, nearestIn_zero])
      (fun t => by
        show back.cast p32 .bf16 .bf16 (routerValues mem (t,col,PUnit.unit)) = _
        rw [router_lane mem sample]; simp only [value16, zero16]; rw [back_cast16s, nearestIn_zero])
      (fun t => mul_zero _)
  unfold scores
  show back.unary p32 .sigmoid (back.cast p32 .bf16 .real (back.cast none .fp32 .bf16
    (dot16 rest (fun i=>(profile rest).cast p32 .bf16 .bf16 (xValues tokens mem i))
      (fun i=>(profile rest).cast p32 .bf16 .bf16 (routerValues mem i)) (row,col,PUnit.unit))))=_
  rw [product, back_cast16, nearestIn_zero, back_widen]
  exact sigmoid_zero rest

theorem initial_scores (rest : Algebra Ext) (tokens : Nat) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) : scores rest tokens mem=remainingWords tokens 0 := by
  funext i
  rcases i with ⟨row,col,⟨⟩⟩
  rw [score_word rest tokens mem sample]
  simp [remainingWords,routeWord]

#axiomsClean score_word
#axiomsClean initial_scores
end
end VeriTile.Triton.FP.MoEPacked.OnN

