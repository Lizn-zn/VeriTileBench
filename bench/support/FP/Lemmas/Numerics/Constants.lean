import bench.support.FP.Rounded.Core

/-! Small numeric facts that several tasks state about their launch shapes. -/
namespace VeriTile.Bench.Lemmas.Numerics

theorem pos_16 : 0 < 16 := by decide
theorem pos_64 : 0 < 64 := by decide
theorem pos_128 : 0 < 128 := by decide
/-- Sequence length written as `62 + 2` in the attention tasks. -/
theorem pos_62_add_2 : 0 < 62+2 := by decide

/-- `257` lies in the binade `[2^8, 2^9)`. -/
theorem log2_abs_257 : Int.log 2 |(257 : ℝ)| = 8 := by
  rw [abs_of_pos (by norm_num)]
  apply le_antisymm
  · have : Int.log 2 (257 : ℝ) < 9 := by
      rw [← Int.lt_zpow_iff_log_lt (by norm_num) (by norm_num)]; norm_num
    omega
  · rw [← Int.zpow_le_iff_le_log (by norm_num) (by norm_num)]; norm_num

#axiomsClean log2_abs_257
end VeriTile.Bench.Lemmas.Numerics
