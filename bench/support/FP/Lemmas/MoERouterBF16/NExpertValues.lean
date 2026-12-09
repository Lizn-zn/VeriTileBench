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
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NExpertModel
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
/-! The expert branch on the sample input in the backend that rounds to nearest.
Only expert 0 has nonzero weights, each `1` on the first hidden unit, so its
output in column 0 is the bf16 activation `unit = 187/256` and every other expert
contributes `0`. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
noncomputable section
set_option maxRecDepth 21000
set_option maxHeartbeats 6300000
set_option linter.unusedSimpArgs false

theorem single_fin (w : ℝ) (off : Nat) :
    singleWord (Ext.fin w) off = Ext.fin (if off = 0 then w else 0) := by
  unfold singleWord; split_ifs <;> rfl

theorem choose_fin (c : Prop) [Decidable c] (a b : ℝ) :
    (if c then Ext.fin a else Ext.fin b) = Ext.fin (if c then a else b) := by
  split_ifs <;> rfl

theorem unit8 : nearestIn f8 unit = Ext.fin unit :=
  near8 187 (-8) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [unit])
/-- Either a kept value or zero is kept. -/
theorem keep_choice (f : VeriTile.Bench.RoundedExt.Format) (c : Prop) [Decidable c] (v : ℝ) (hv : nearestIn f v = Ext.fin v) :
    nearestIn f (if c then v else 0) = Ext.fin (if c then v else 0) := by
  by_cases h : c
  · rw [if_pos h]; exact hv
  · rw [if_neg h]; exact nearestIn_zero _

theorem silu_one (rest : Algebra Ext) : siluValue rest (Ext.fin 1) = Ext.fin unit := by
  obtain ⟨s, hs, r⟩ := sigmoid_one
  show back.cast none .real .bf16 (back.binary p32 .real .mul (back.cast p32 .bf16 .real (Ext.fin 1))
    (back.unary p32 .sigmoid (back.cast p32 .bf16 .real (Ext.fin 1)))) = _
  rw [back_widen, hs, back_mul, back_cast16, r]

theorem silu_zero (rest : Algebra Ext) : siluValue rest (Ext.fin 0) = Ext.fin 0 := by
  show back.cast none .real .bf16 (back.binary p32 .real .mul (back.cast p32 .bf16 .real (Ext.fin 0))
    (back.unary p32 .sigmoid (back.cast p32 .bf16 .real (Ext.fin 0)))) = _
  rw [back_widen, sigmoid_zero rest, back_mul, back_cast16, zero_mul, nearestIn_zero]

/-- The activation when gate and up projections are both `1` or both `0`. -/
theorem activation_pair (rest : Algebra Ext) (c : Prop) [Decidable c] :
    activationValue rest (Ext.fin (if c then 1 else 0)) (Ext.fin (if c then 1 else 0)) =
      Ext.fin (if c then unit else 0) := by
  by_cases h : c
  · rw [if_pos h, if_pos h]
    show back.cast none .bf16 .bf16 (back.binary p32 .bf16 .mul (siluValue rest (Ext.fin 1)) (Ext.fin 1)) = _
    rw [silu_one, back_mul16s, mul_one, unit8, back_cast16, unit8]
  · rw [if_neg h, if_neg h]
    show back.cast none .bf16 .bf16 (back.binary p32 .bf16 .mul (siluValue rest (Ext.fin 0)) (Ext.fin 0)) = _
    rw [silu_zero, back_mul16s, mul_zero, nearestIn_zero, back_cast16, nearestIn_zero]

end
end VeriTile.Triton.FP.MoETopKRenorm.OnN

