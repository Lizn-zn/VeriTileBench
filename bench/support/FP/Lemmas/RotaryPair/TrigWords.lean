import Mathlib.Analysis.Complex.Trigonometric
import bench.support.FP.DenseTile
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith

namespace VeriTile.Triton.FP.RotaryWords

noncomputable section
open VeriTile Triton
open scoped BigOperators

/-- A rational certificate for the nearest-even FP32 sine and cosine at one. -/
def taylorAtOne : ℂ := ∑ k ∈ Finset.range 14, Complex.I ^ k / k.factorial

theorem taylor_real : taylorAtOne.re = 258805669 / 479001600 := by
  unfold taylorAtOne
  norm_num [Finset.sum_range_succ, pow_succ, Complex.mul_re, Complex.mul_im]

theorem taylor_imag : taylorAtOne.im = 209594293 / 249080832 := by
  unfold taylorAtOne
  norm_num [Finset.sum_range_succ, pow_succ, Complex.mul_re, Complex.mul_im]

theorem taylor_error :
    ‖Complex.exp Complex.I - taylorAtOne‖ ≤ 15 / (87178291200 * 14) := by
  have bound := Complex.exp_bound (x:=Complex.I) (n:=14) (by simp) (by decide)
  norm_num [taylorAtOne, Nat.factorial, div_eq_mul_inv] at bound ⊢
  exact bound

def cosineOne : FP.Value .fp32 := FP.Value.ofBits .fp32 0x3f0a5140
def sineOne : FP.Value .fp32 := FP.Value.ofBits .fp32 0x3f576aa4

theorem cosine_word : cosineOne.toRat? = some (141637/262144) := by decide +kernel
theorem sine_word : sineOne.toRat? = some (3529385/4194304) := by decide +kernel

theorem cosine_one_midpoints :
    |Real.cos 1 - (141637/262144 : ℝ)| < 1/33554432 := by
  have h := (Complex.abs_re_le_norm (Complex.exp Complex.I - taylorAtOne)).trans taylor_error
  rw [Complex.sub_re, taylor_real] at h
  rw [show Complex.I=(↑(1 : ℝ) : ℂ)*Complex.I by simp, Complex.exp_ofReal_mul_I_re] at h
  have enclosure := abs_le.mp h
  apply abs_lt.mpr
  constructor <;> linarith only [enclosure.1,enclosure.2]

theorem sine_one_midpoints :
    |Real.sin 1 - (3529385/4194304 : ℝ)| < 1/33554432 := by
  have h := (Complex.abs_im_le_norm (Complex.exp Complex.I - taylorAtOne)).trans taylor_error
  rw [Complex.sub_im, taylor_imag] at h
  rw [show Complex.I=(↑(1 : ℝ) : ℂ)*Complex.I by simp, Complex.exp_ofReal_mul_I_im] at h
  have enclosure := abs_le.mp h
  apply abs_lt.mpr
  constructor <;> linarith only [enclosure.1,enclosure.2]

#axiomsClean taylor_real
#axiomsClean taylor_imag
#axiomsClean taylor_error
#axiomsClean cosine_word
#axiomsClean sine_word
#axiomsClean cosine_one_midpoints
#axiomsClean sine_one_midpoints

end
end VeriTile.Triton.FP.RotaryWords
