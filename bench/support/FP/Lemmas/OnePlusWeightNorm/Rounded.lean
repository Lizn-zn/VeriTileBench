import bench.support.FP.Rounded.Single
import VeriTile.Triton.DSL.PythonConstants
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import bench.support.FP.DenseTile
import bench.support.FP.Lemmas.RMSNorm.Source
import Mathlib.Tactic.DSimpPercent
import Mathlib.Util.TermReduce
import Mathlib.Data.Real.Sqrt
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.RMSNorm.Model
import bench.support.FP.Lemmas.RMSNorm.Rounded
set_option autoImplicit false
/-! `gemma_one_plus_w_bf16` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Every input element is one and every weight is `2^-8 + 2^-22`. The
normalised activation `z` is just below one. The original stores the bf16
rounding of `z·(1 + w)`, which stays below the midpoint `1 + 2^-8` and rounds
to `1`. The candidate rounds the two factors first: `z` becomes `1` and
`1 + w`, just above the midpoint, becomes `1 + 2^-7`, so it stores `1 + 2^-7`. -/
namespace VeriTile.Bench.Lemmas.OnePlusWeightNorm.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest

open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset Generic.normalized
  Generic.sumSquares Generic.widenedInput)
open VeriTile.Bench.Lemmas.RMSNorm.Rounded (t0 rr rr_pos rr_le_one rr_ge rsqrt_value)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-! ### Real facts -/

theorem t0_small : t0 ≤ 1 - (2 : ℝ) ^ (-(22 : ℤ)) := by
  have s : (2 : ℝ) ^ (-(22 : ℤ)) = 1 / 4194304 := by norm_num
  have eps : (0 : ℝ) < 2048 * (1 * 1) / 2048.0 + 0.000001 := by norm_num
  have root : 1 / (1 - 1 / 4194304 : ℝ) ≤ Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001) := by
    apply Real.le_sqrt_of_sq_le
    norm_num
  have sp := Real.sqrt_pos.mpr eps
  rw [s]
  unfold t0
  rw [div_le_iff₀ sp]
  have c : (0 : ℝ) < 1 - 1 / 4194304 := by norm_num
  have := mul_le_mul_of_nonneg_left root c.le
  rw [mul_one_div_cancel c.ne'] at this
  exact this

theorem rr_small : rr ≤ 1 - (2 : ℝ) ^ (-(22 : ℤ)) := by
  have m := roundP_mono (p := 24) (by norm_num) t0_small
  have rep : roundP 24 (1 - (2 : ℝ) ^ (-(22 : ℤ))) = 1 - (2 : ℝ) ^ (-(22 : ℤ)) := by
    have h := roundP_of_int_mul (p := 24) (by norm_num) 4194303 (-22) (by norm_num)
    have e : ((4194303 : ℤ) : ℝ) * (2 : ℝ) ^ (-22 : ℤ) = 1 - (2 : ℝ) ^ (-(22 : ℤ)) := by norm_num
    rw [e] at h; exact h
  rw [rep] at m; exact m

theorem rr_lower : (1 : ℝ) - 1 / 524288 ≤ rr := by
  have h := rr_ge
  have s : (2 : ℝ) ^ (-(19 : ℤ)) = 1 / 524288 := by norm_num
  rw [s] at h; exact h

theorem rr_upper : rr ≤ 1 - 1 / 4194304 := by
  have h := rr_small
  have s : (2 : ℝ) ^ (-(22 : ℤ)) = 1 / 4194304 := by norm_num
  rw [s] at h; exact h

/-- The activation rounds to one in bf16. -/
theorem round_rr : roundP 8 rr = 1 := by
  have lo := rr_lower
  have hi := rr_upper
  have h := roundP_half (p := 8) (by norm_num) (x := rr) (by linarith) (by linarith) 256
    (rne_unique _ _ (Or.inl (by
      rw [abs_lt]; constructor <;> norm_num <;> nlinarith)))
  rw [h]; norm_num

/-! ### The two stored values -/

/-! ### Assembly -/

end
end VeriTile.Bench.Lemmas.OnePlusWeightNorm.Rounded

