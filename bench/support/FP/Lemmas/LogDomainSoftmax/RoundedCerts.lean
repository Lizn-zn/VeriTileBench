import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Complex.ExponentialBounds
set_option autoImplicit false
/-! Interval certificates for the `ben_softmax_logdomain` counterexample: the
three transcendental values `2^(v·c)`, `log s` and `2^((v - L)·c)` each lie
strictly inside one fp32 rounding interval. Each bound is a degree-13 Taylor
enclosure of `exp(x/8)` raised to the eighth power, with `log 2` taken from
`Real.log_two_near_10`. -/
namespace VeriTile.Bench.Lemmas.LogDomainSoftmax.RoundedCerts
noncomputable section
set_option maxHeartbeats 20000000
set_option maxRecDepth 20000

theorem exp_lower (x lo : ℝ) (hx : |x/8| ≤ 1) (hlo : 0 ≤ lo)
    (h : lo ≤ (∑ k ∈ Finset.range 14, (x/8)^k/(k.factorial : ℝ)) - |x/8|^14 * ((15:ℝ)/((Nat.factorial 14 : ℝ) * 14))) :
    lo^8 ≤ Real.exp x := by
  have b := Real.exp_bound hx (n := 14) (by norm_num)
  have e : Real.exp x = Real.exp (x/8) ^ 8 := by rw [← Real.exp_nat_mul]; congr 1; ring
  rw [e]
  apply pow_le_pow_left₀ hlo
  have := (abs_le.mp b).1
  push_cast at this ⊢
  linarith

theorem exp_upper (x hi : ℝ) (hx : |x/8| ≤ 1)
    (h : (∑ k ∈ Finset.range 14, (x/8)^k/(k.factorial : ℝ)) + |x/8|^14 * ((15:ℝ)/((Nat.factorial 14 : ℝ) * 14)) ≤ hi) :
    Real.exp x ≤ hi^8 := by
  have b := Real.exp_bound hx (n := 14) (by norm_num)
  have e : Real.exp x = Real.exp (x/8) ^ 8 := by rw [← Real.exp_nat_mul]; congr 1; ring
  rw [e]
  apply pow_le_pow_left₀ (Real.exp_pos _).le
  have := (abs_le.mp b).2
  push_cast at this ⊢
  linarith

theorem E_bounds : (25229467/33554432) < (2:ℝ) ^ ((-526583689924471641/1280000000000000000) : ℝ) ∧ (2:ℝ) ^ ((-526583689924471641/1280000000000000000) : ℝ) < (25229469/33554432) := by
  rw [Real.rpow_def_of_pos (by norm_num : (0:ℝ) < 2)]
  have l2 := abs_le.mp Real.log_two_near_10
  have ha : ((-164381386422213981/576460752303423488) : ℝ) ≤ Real.log 2 * (-526583689924471641/1280000000000000000) := by nlinarith [l2.1, l2.2]
  have hb : Real.log 2 * (-526583689924471641/1280000000000000000) ≤ ((-328762772749567077/1152921504606846976) : ℝ) := by nlinarith [l2.1, l2.2]
  have lo := exp_lower (-164381386422213981/576460752303423488) (4450199780072580279/4611686018427387904) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  have hi := exp_upper (-328762772749567077/1152921504606846976) (2225099890059174931/2305843009213693952) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  constructor
  · exact lt_of_lt_of_le (by norm_num) (lo.trans (Real.exp_le_exp.mpr ha))
  · exact lt_of_le_of_lt ((Real.exp_le_exp.mpr hb).trans hi) (by norm_num)

theorem L_bounds : (18531773/4194304) < Real.log (695891611/8388608) ∧ Real.log (695891611/8388608) < (18531775/4194304) := by
  have hs : (0:ℝ) < (695891611/8388608) := by norm_num
  have hi := exp_upper (18531773/4194304) (32046172559188149439/18446744073709551616) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  have lo := exp_lower (18531775/4194304) (32046174469288826775/18446744073709551616) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  constructor
  · rw [Real.lt_log_iff_exp_lt hs]; exact lt_of_le_of_lt hi (by norm_num)
  · rw [Real.log_lt_iff_lt_exp hs]; exact lt_of_lt_of_le (by norm_num) lo

theorem Y_bounds : (19464193/2147483648) < (2:ℝ) ^ ((-71153019709548843740751/10485760000000000000000) : ℝ) ∧ (2:ℝ) ^ ((-71153019709548843740751/10485760000000000000000) : ℝ) < (19464195/2147483648) := by
  rw [Real.rpow_def_of_pos (by norm_num : (0:ℝ) < 2)]
  have l2 := abs_le.mp Real.log_two_near_10
  have ha : ((-5422738022642323123/1152921504606846976) : ℝ) ≤ Real.log 2 * (-71153019709548843740751/10485760000000000000000) := by nlinarith [l2.1, l2.2]
  have hb : Real.log 2 * (-71153019709548843740751/10485760000000000000000) ≤ ((-677842252634706459/144115188075855872) : ℝ) := by nlinarith [l2.1, l2.2]
  have lo := exp_lower (-5422738022642323123/1152921504606846976) (2561669223222693305/4611686018427387904) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  have hi := exp_upper (-677842252634706459/144115188075855872) (10246676894629307541/18446744073709551616) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  constructor
  · exact lt_of_lt_of_le (by norm_num) (lo.trans (Real.exp_le_exp.mpr ha))
  · exact lt_of_le_of_lt ((Real.exp_le_exp.mpr hb).trans hi) (by norm_num)

end
end VeriTile.Bench.Lemmas.LogDomainSoftmax.RoundedCerts

