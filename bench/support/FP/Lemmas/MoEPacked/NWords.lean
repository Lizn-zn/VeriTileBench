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
import bench.support.FP.Lemmas.MoERouterBF16.NExpertValues
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
/-! Scalar facts for the `moe__s16` counterexample in the backend that keeps fp32
arithmetic exact and rounds everything else to nearest.

Every token routes to experts 0 to 5 with the same fp32 weight. Only expert 0 has
nonzero weights: gate and up are `1` on the first hidden unit, so its activation
in column 0 is `unit = 187/256`; its down weight is `179/128`.
* The original projects first, `round16(unit · 179/128) = 131/128`, then scales:
  `round16(131/128 · w) = 247/512`.
* The candidate scales first, `round16(unit · w) = 11/32`, then projects:
  `round16(11/32 · 179/128) = 123/256`. -/
namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (roundP_at)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 p32 unit near8_at)
noncomputable section
set_option linter.unusedSimpArgs false

alias back_cast16s := VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded.back_cast16s

/-- Gate weight of expert 0 on the first hidden unit. -/
abbrev tiny16 : Ext := one16
/-- Up weight of expert 0 on the first hidden unit. -/
abbrev big16 : Ext := one16
/-- The bf16 activation of expert 0 in column 0. -/
abbrev half16 : Ext := Ext.fin unit
/-- Down weight of expert 0 from column 0 to output 0. -/
abbrev downWord : Ext := Ext.fin (179 / 128)

/-- The routing weight as the kernel computes and stores it in fp32 (exact). -/
def exactWeight : ℝ := 1 / 2 / ((∑ _k : Fin 6, (1 / 2 : ℝ)) + 0.00000000000000000001) * 2.826

/-- The routing weight after an fp32 load. -/
def weightReal : ℝ := 15804137 / 33554432

def routeWeight : Ext := Ext.fin exactWeight
def packedWeight : Ext := Ext.fin weightReal

/-- Rounding to fp32 a positive value in `[2^e, 2^(e+1))` strictly within half a
unit of `m` units in the last place. -/
theorem near24_at (e m : ℤ) {x : ℝ} (lo : -100 ≤ e) (hi : e + 1 ≤ 100)
    (h1 : (2 : ℝ) ^ e ≤ x) (h2 : x < (2 : ℝ) ^ (e + 1))
    (close : |x / (2 : ℝ) ^ (e - 23) - (m : ℝ)| < 1 / 2) :
    nearestIn f24 x = Ext.fin ((m : ℝ) * (2 : ℝ) ^ (e - 23)) := by
  have pos : 0 < x := lt_of_lt_of_le (two_zpow_pos e) h1
  have small : (2 : ℝ) ^ (-100 : ℤ) ≤ |x| := by
    rw [abs_of_pos pos]
    exact le_trans (zpow_le_zpow_right₀ (by norm_num) lo) h1
  have large : |x| ≤ (2 : ℝ) ^ (100 : ℤ) := by
    rw [abs_of_pos pos]
    exact le_trans h2.le (zpow_le_zpow_right₀ (by norm_num) hi)
  rw [nearestIn_mid f24 x small large (by norm_num) (by norm_num [Format.jmin])]
  have r := roundP_at (p := 24) e h1 h2 m (rne_unique _ _ (Or.inl (by rw [abs_sub_comm]; simpa using close)))
  show Ext.fin (roundP 24 x) = _
  rw [r]; norm_num

theorem exact_weight_value : exactWeight = 1 / 2 / (3 + 0.00000000000000000001) * 2.826 := by
  simp only [exactWeight, Finset.sum_const, Finset.card_univ, Fintype.card_fin]; norm_num

theorem weight_round : nearestIn f24 exactWeight = Ext.fin weightReal := by
  have two : (2 : ℝ) ^ ((-2 : ℤ) - 23) = 1 / 33554432 := by norm_num
  have h := near24_at (-2) 15804137 (x := exactWeight) (by norm_num) (by norm_num)
    (by rw [exact_weight_value]; norm_num) (by rw [exact_weight_value]; norm_num)
    (by rw [exact_weight_value, two, abs_lt]; constructor <;> norm_num)
  rw [h, two, weightReal]; norm_num

theorem weight_keep : nearestIn f24 weightReal = Ext.fin weightReal :=
  near24 15804137 (-25) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [weightReal])

/-- Loading the stored routing weight. -/
theorem load_weight : back.fp32Load routeWeight = packedWeight :=
  (back_load _).trans weight_round

/-- Reloading the packed weight keeps it. -/
theorem reload_weight : back.fp32Load packedWeight = packedWeight :=
  (back_load _).trans weight_keep

/-- A bf16 lane scaled by the routing weight in fp32 and narrowed to bf16. -/
def weightActivation (a : Ext) : Ext :=
  back.cast none .real .bf16 (back.binary p32 .real .mul (back.cast p32 .bf16 .real a) packedWeight)

theorem weight_activation_fin (a : ℝ) :
    weightActivation (Ext.fin a) = nearestIn f8 (a * weightReal) := by
  rw [weightActivation, back_widen, packedWeight, back_mul, back_cast16]

/-- The original's projected value: `round16(unit · 179/128) = 131/128`. -/
theorem projected_original : nearestIn f8 (unit * (179 / 128)) = Ext.fin (131 / 128) := by
  have two : (2 : ℝ) ^ ((0 : ℤ) - 7) = 1 / 128 := by norm_num
  have h := near8_at 0 131 (x := unit * (179 / 128)) (by norm_num) (by norm_num)
    (by norm_num [unit]) (by norm_num [unit])
    (by rw [two, abs_lt]; constructor <;> norm_num [unit])
  rw [h, two]; norm_num

/-- The original's stored value: `round16(131/128 · w) = 247/512`. -/
theorem late_weight : weightActivation (Ext.fin (131 / 128)) = Ext.fin (247 / 512) := by
  rw [weight_activation_fin]
  have two : (2 : ℝ) ^ ((-2 : ℤ) - 7) = 1 / 512 := by norm_num
  have h := near8_at (-2) 247 (x := 131 / 128 * weightReal) (by norm_num) (by norm_num)
    (by norm_num [weightReal]) (by norm_num [weightReal])
    (by rw [two, abs_lt]; constructor <;> norm_num [weightReal])
  rw [h, two]; norm_num

/-- The candidate's scaled activation: `round16(unit · w) = 11/32`. -/
theorem early_scale : weightActivation half16 = Ext.fin (11 / 32) := by
  rw [half16, weight_activation_fin]
  have two : (2 : ℝ) ^ ((-2 : ℤ) - 7) = 1 / 512 := by norm_num
  have h := near8_at (-2) 176 (x := unit * weightReal) (by norm_num) (by norm_num)
    (by norm_num [unit, weightReal]) (by norm_num [unit, weightReal])
    (by rw [two, abs_lt]; constructor <;> norm_num [unit, weightReal])
  rw [h, two]; norm_num

/-- The candidate's stored value: `round16(11/32 · 179/128) = 123/256`. -/
theorem projected_candidate : nearestIn f8 (11 / 32 * (179 / 128)) = Ext.fin (123 / 256) := by
  have two : (2 : ℝ) ^ ((-2 : ℤ) - 7) = 1 / 512 := by norm_num
  have h := near8_at (-2) 246 (x := 11 / 32 * (179 / 128)) (by norm_num) (by norm_num)
    (by norm_num) (by norm_num)
    (by rw [two, abs_lt]; constructor <;> norm_num)
  rw [h, two]; norm_num

theorem no_contribution : weightActivation zero16 = zero16 := by
  rw [zero16, weight_activation_fin, zero_mul, nearestIn_zero]

/-- The values the two kernels store in `out[0]`. -/
abbrev originalResult : Ext := Ext.fin (247 / 512)
abbrev candidateResult : Ext := Ext.fin (123 / 256)

theorem results_differ : originalResult ≠ candidateResult := by
  intro h
  injection h with h
  norm_num at h

#axiomsClean late_weight
#axiomsClean early_scale
#axiomsClean projected_original
#axiomsClean projected_candidate
#axiomsClean load_weight
#axiomsClean results_differ
end
end VeriTile.Triton.FP.MoEPacked.OnN

