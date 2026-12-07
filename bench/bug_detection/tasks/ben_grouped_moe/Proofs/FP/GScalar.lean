import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GBase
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
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoERouterBF16.NScalar

/-! Scalar rounding facts for the `moe_router_bf16` counterexample. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (rep roundP_at two_rpow_neg)
noncomputable section
set_option linter.unusedSimpArgs false

alias near8_at := VeriTile.Triton.FP.MoETopKRenorm.OnN.near8_at

/-- Rounding to bf16 a positive value in the binade `[2^e, 2^(e+1))` that lies
exactly halfway between two neighbours, the even one being `m` units. -/
theorem near8_even (e m : ℤ) {x : ℝ} (lo : -100 ≤ e) (hi : e + 1 ≤ 100)
    (h1 : (2 : ℝ) ^ e ≤ x) (h2 : x < (2 : ℝ) ^ (e + 1))
    (tie : |x / (2 : ℝ) ^ (e - 7) - (m : ℝ)| = 1 / 2) (even : Even m) :
    nearestIn f8 x = Ext.fin ((m : ℝ) * (2 : ℝ) ^ (e - 7)) := by
  have pos : 0 < x := lt_of_lt_of_le (two_zpow_pos e) h1
  have small : (2 : ℝ) ^ (-100 : ℤ) ≤ |x| := by
    rw [abs_of_pos pos]
    exact le_trans (zpow_le_zpow_right₀ (by norm_num) lo) h1
  have large : |x| ≤ (2 : ℝ) ^ (100 : ℤ) := by
    rw [abs_of_pos pos]
    exact le_trans h2.le (zpow_le_zpow_right₀ (by norm_num) hi)
  rw [nearestIn_mid f8 x small large (by norm_num) (by norm_num [Format.jmin])]
  have r := roundP_at (p := 8) e h1 h2 m (rne_unique _ _ (Or.inr ⟨by rw [abs_sub_comm]; simpa using tie, even⟩))
  show Ext.fin (roundP 8 x) = _
  rw [r]; norm_num

/-- The exponential `exp(-1)` as the backend evaluates it before rounding. -/
def decay : ℝ := (2 : ℝ) ^ (-((1 : ℝ) * 1.4426950408889634))

theorem decay_lo : 375 / 1024 ≤ decay := by
  have mono : (2 : ℝ) ^ (-13 / 9 : ℝ) ≤ decay :=
    Real.rpow_le_rpow_of_exponent_le (by norm_num) (by norm_num)
  have ninth : ((2 : ℝ) ^ (-13 / 9 : ℝ)) ^ 9 = 1 / (2 : ℝ) ^ 13 := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num),
      show (-13 / 9 : ℝ) * ((9 : ℕ) : ℝ) = -((13 : ℕ) : ℝ) by norm_num, two_rpow_neg]
  have pos : 0 < (2 : ℝ) ^ (-13 / 9 : ℝ) := Real.rpow_pos_of_pos (by norm_num) _
  have : (375 : ℝ) / 1024 ≤ (2 : ℝ) ^ (-13 / 9 : ℝ) := by
    by_contra h
    push Not at h
    have small := pow_lt_pow_left₀ h pos.le (by norm_num : (9 : ℕ) ≠ 0)
    rw [ninth] at small
    norm_num at small
  linarith

theorem decay_hi : decay ≤ 381 / 1024 := by
  have mono : decay ≤ (2 : ℝ) ^ (-10 / 7 : ℝ) :=
    Real.rpow_le_rpow_of_exponent_le (by norm_num) (by norm_num)
  have seventh : ((2 : ℝ) ^ (-10 / 7 : ℝ)) ^ 7 = 1 / (2 : ℝ) ^ 10 := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num),
      show (-10 / 7 : ℝ) * ((7 : ℕ) : ℝ) = -((10 : ℕ) : ℝ) by norm_num, two_rpow_neg]
  have : (2 : ℝ) ^ (-10 / 7 : ℝ) ≤ 381 / 1024 := by
    by_contra h
    push Not at h
    have big := pow_lt_pow_left₀ h (by norm_num) (by norm_num : (7 : ℕ) ≠ 0)
    rw [seventh] at big
    norm_num at big
  linarith

/-- The rounded exponential stays in the same window. -/
theorem decay_window : In (375 / 1024) (381 / 1024) (nearestIn f24 decay) :=
  near_in f24 (by norm_num) (by norm_num) (by norm_num [Format.jmin])
    (rep 24 (by norm_num) 375 (-10) (by norm_num) _ (by norm_num))
    (rep 24 (by norm_num) 381 (-10) (by norm_num) _ (by norm_num))
    (by norm_num) (by norm_num) decay_lo decay_hi

/-- The bf16 value of `silu(1)`. -/
def unit : ℝ := 187 / 256

theorem unit_round {s : ℝ} (lower : (1024 : ℝ) / 1405 ≤ s) (upper : s ≤ (1024 : ℝ) / 1399) :
    nearestIn f8 (1 * s) = Ext.fin unit := by
  have two : (2 : ℝ) ^ (-8 : ℤ) = 1 / 256 := by norm_num
  have h := near8_at (-1) 187 (x := 1 * s) (by norm_num) (by norm_num)
    (by rw [one_mul]; norm_num; linarith) (by rw [one_mul]; norm_num; linarith)
    (by
      rw [one_mul, show ((-1 : ℤ) - 7) = -8 by norm_num, two, abs_lt]
      constructor <;> push_cast <;> linarith)
  rw [h, unit, show ((-1 : ℤ) - 7) = -8 by norm_num, two]; norm_num

/-- `sigmoid(1)` at fp32, then rounded to bf16, is `187/256`. -/
theorem sigmoid_one : ∃ s : ℝ, back.unary p32 .sigmoid (.fin 1) = .fin s ∧ nearestIn f8 (1 * s) = Ext.fin unit := by
  obtain ⟨e, he, e1, e2⟩ := decay_window
  have pos : (1 : ℝ) + e ≠ 0 := by linarith
  have denom : (0 : ℝ) < 1 + e := by linarith
  have lower : (1024 : ℝ) / 1405 ≤ 1 / (1 + e) := by
    rw [div_le_div_iff₀ (by norm_num) denom]; linarith
  have upper : 1 / (1 + e) ≤ (1024 : ℝ) / 1399 := by
    rw [div_le_div_iff₀ denom (by norm_num)]; linarith
  exact ⟨1 / (1 + e), back_sigmoid 1 e he pos, unit_round lower upper⟩

end
end VeriTile.Triton.FP.GroupedMoE.OnG
