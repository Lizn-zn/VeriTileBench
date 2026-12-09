import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Complex.ExponentialBounds
import bench.support.FP.Lemmas.LogDomainSoftmax.RoundedCerts

/-! Interval certificates for the `ben_ce_vocab_parallel` counterexample: six
transcendental values (three exponentials `2^(t·c)` and three logarithms) each
lie strictly inside one fp32 rounding interval. Each bound is a degree-13
Taylor enclosure of `exp(x/8)` raised to the eighth power, with `log 2` taken
from `Real.log_two_near_10`. -/
namespace VeriTile.Bench.BugDetection.ben_ce_vocab_parallel.Certs
noncomputable section
set_option maxHeartbeats 20000000
set_option maxRecDepth 20000

alias exp_lower := VeriTile.Bench.Lemmas.LogDomainSoftmax.RoundedCerts.exp_lower

alias exp_upper := VeriTile.Bench.Lemmas.LogDomainSoftmax.RoundedCerts.exp_upper

theorem E_bounds : (18212285/8589934592) < (2:ℝ) ^ ((-1421054615275628949/160000000000000000) : ℝ) ∧ (2:ℝ) ^ ((-1421054615275628949/160000000000000000) : ℝ) < (18212287/8589934592) := by
  rw [Real.rpow_def_of_pos (by norm_num : (0:ℝ) < 2)]
  have l2 := abs_le.mp Real.log_two_near_10
  have ha : ((-7097673013737239283/1152921504606846976) : ℝ) ≤ Real.log 2 * (-1421054615275628949/160000000000000000) := by nlinarith [l2.1, l2.2]
  have hb : Real.log 2 * (-1421054615275628949/160000000000000000) ≤ ((-7097673011689283751/1152921504606846976) : ℝ) := by nlinarith [l2.1, l2.2]
  have lo := exp_lower (-7097673013737239283/1152921504606846976) (8545088144404970677/18446744073709551616) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  have hi := exp_upper (-7097673011689283751/1152921504606846976) (8545088146313899233/18446744073709551616) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  constructor
  · exact lt_of_lt_of_le (by norm_num) (lo.trans (Real.exp_le_exp.mpr ha))
  · exact lt_of_le_of_lt ((Real.exp_le_exp.mpr hb).trans hi) (by norm_num)

theorem La_bounds : (17503983/33554432) < Real.log (7236251485/4294967296) ∧ Real.log (7236251485/4294967296) < (17503985/33554432) := by
  have hs : (0:ℝ) < (7236251485/4294967296) := by norm_num
  have hi := exp_upper (17503983/33554432) (19689692983055756791/18446744073709551616) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  have lo := exp_lower (17503985/33554432) (19689693129755401835/18446744073709551616) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  constructor
  · rw [Real.lt_log_iff_exp_lt hs]; exact lt_of_le_of_lt hi (by norm_num)
  · rw [Real.log_lt_iff_lt_exp hs]; exact lt_of_lt_of_le (by norm_num) lo

theorem Lnb_bounds : (24436015/4194304) < Real.log (339) ∧ Real.log (339) < (24436017/4194304) := by
  have hs : (0:ℝ) < (339) := by norm_num
  have hi := exp_upper (24436015/4194304) (38211552021816552329/18446744073709551616) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  have lo := exp_lower (24436017/4194304) (38211554299397253819/18446744073709551616) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  constructor
  · rw [Real.lt_log_iff_exp_lt hs]; exact lt_of_le_of_lt hi (by norm_num)
  · rw [Real.log_lt_iff_lt_exp hs]; exact lt_of_lt_of_le (by norm_num) lo

theorem Z_bounds : (28628621/67108864) < (2:ℝ) ^ ((-12887472171182634490311/10485760000000000000000) : ℝ) ∧ (2:ℝ) ^ ((-12887472171182634490311/10485760000000000000000) : ℝ) < (28628623/67108864) := by
  rw [Real.rpow_def_of_pos (by norm_num : (0:ℝ) < 2)]
  have l2 := abs_le.mp Real.log_two_near_10
  have ha : ((-982184391382030985/1152921504606846976) : ℝ) ≤ Real.log 2 * (-12887472171182634490311/10485760000000000000000) := by nlinarith [l2.1, l2.2]
  have hb : Real.log 2 * (-12887472171182634490311/10485760000000000000000) ≤ ((-491092195549316237/576460752303423488) : ℝ) := by nlinarith [l2.1, l2.2]
  have lo := exp_lower (-982184391382030985/1152921504606846976) (8291675471719952263/9223372036854775808) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  have hi := exp_upper (-491092195549316237/576460752303423488) (16583350943949446693/18446744073709551616) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  constructor
  · exact lt_of_lt_of_le (by norm_num) (lo.trans (Real.exp_le_exp.mpr ha))
  · exact lt_of_le_of_lt ((Real.exp_le_exp.mpr hb).trans hi) (by norm_num)

theorem Lj_bounds : (23843361/67108864) < Real.log (47868743/33554432) ∧ Real.log (47868743/33554432) < (23843363/67108864) := by
  have hs : (0:ℝ) < (47868743/33554432) := by norm_num
  have hi := exp_upper (23843361/67108864) (4821115059881193219/4611686018427387904) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  have lo := exp_lower (23843363/67108864) (9642230155682492825/9223372036854775808) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  constructor
  · rw [Real.lt_log_iff_exp_lt hs]; exact lt_of_le_of_lt hi (by norm_num)
  · rw [Real.log_lt_iff_lt_exp hs]; exact lt_of_lt_of_le (by norm_num) lo

theorem Lo_bounds : (29425663/33554432) < Real.log (5161616981/2147483648) ∧ Real.log (5161616981/2147483648) < (29425665/33554432) := by
  have hs : (0:ℝ) < (5161616981/2147483648) := by norm_num
  have hi := exp_upper (29425663/33554432) (5145963689251963517/4611686018427387904) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  have lo := exp_lower (29425665/33554432) (20583854910369523501/18446744073709551616) (by norm_num) (by norm_num) (by norm_num [Finset.sum_range_succ, Nat.factorial])
  constructor
  · rw [Real.lt_log_iff_exp_lt hs]; exact lt_of_le_of_lt hi (by norm_num)
  · rw [Real.log_lt_iff_lt_exp hs]; exact lt_of_lt_of_le (by norm_num) lo

end
end VeriTile.Bench.BugDetection.ben_ce_vocab_parallel.Certs
