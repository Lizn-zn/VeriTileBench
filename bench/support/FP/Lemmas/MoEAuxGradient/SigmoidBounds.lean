import Mathlib.Analysis.Complex.ExponentialBounds
import VeriTile.Triton.Float.ScalarOps
import VeriTile.Meta.StatementAudit
import bench.support.FP.PortTable

namespace VeriTile.Bench.Lemmas.MoEAuxGradient.GradientWitness

open VeriTile.Triton

noncomputable section

def fp32Value (word : Nat) : Rat :=
  (FP.Value.ofBits .fp32 word).toRat?.getD 0

/-- Midpoints between consecutive positive normal FP32 words. -/
def lowerMidpoint (word : Nat) : Rat :=
  (fp32Value (word - 1) + fp32Value word) / 2

def upperMidpoint (word : Nat) : Rat :=
  (fp32Value word + fp32Value (word + 1)) / 2

def sigmoidWordInterval (x : ℝ) (word : Nat) : Prop :=
  (lowerMidpoint word : ℝ) < 1 / (1 + Real.exp x) ∧
    1 / (1 + Real.exp x) < (upperMidpoint word : ℝ)

private theorem sigmoid_from_exp (x lower upper lo hi : ℝ)
    (low : lower ≤ Real.exp x) (high : Real.exp x ≤ upper)
    (loPos : 0 ≤ lo) (hiPos : 0 ≤ hi)
    (below : lo * (1 + upper) < 1) (above : 1 < hi * (1 + lower)) :
    lo < 1 / (1 + Real.exp x) ∧ 1 / (1 + Real.exp x) < hi := by
  have positive : 0 < 1 + Real.exp x := by positivity
  have denominatorLow : 1 + lower ≤ 1 + Real.exp x := by linarith
  have denominatorHigh : 1 + Real.exp x ≤ 1 + upper := by linarith
  constructor
  · apply (lt_div_iff₀ positive).2
    exact lt_of_le_of_lt (mul_le_mul_of_nonneg_left denominatorHigh loPos) below
  · apply (div_lt_iff₀ positive).2
    exact lt_of_lt_of_le above (mul_le_mul_of_nonneg_left denominatorLow hiPos)

private def expOneLower : ℝ := 2.71828182845904523534
private def expOneUpper : ℝ := 2.71828182845904523538

private theorem exp_one_bounds : expOneLower ≤ Real.exp 1 ∧ Real.exp 1 ≤ expOneUpper := by
  have bound := abs_sub_le_iff.mp Real.exp_one_near_20
  norm_num [expOneLower, expOneUpper]
  constructor <;> linarith [bound.1, bound.2]

private theorem exp_nat_bounds (n : Nat) :
    expOneLower ^ n ≤ Real.exp (n : ℝ) ∧ Real.exp (n : ℝ) ≤ expOneUpper ^ n := by
  have atOne : Real.exp (n : ℝ) = Real.exp 1 ^ n := by
    simpa using (Real.exp_nat_mul (1 : ℝ) n)
  rw [atOne]
  exact ⟨pow_le_pow_left₀ (by norm_num [expOneLower]) exp_one_bounds.1 n,
    pow_le_pow_left₀ (Real.exp_pos 1).le exp_one_bounds.2 n⟩

private def expEighthLower : ℝ := 1.13314845306
private def expEighthUpper : ℝ := 1.13314845308

private theorem exp_eighth_bounds :
    expEighthLower ≤ Real.exp (1 / 8) ∧ Real.exp (1 / 8) ≤ expEighthUpper := by
  have error := Real.exp_bound (x := (1 / 8 : ℝ)) (n := 12) (by norm_num) (by decide)
  norm_num [Finset.sum_range_succ] at error
  have interval := abs_sub_le_iff.mp error
  norm_num [expEighthLower, expEighthUpper]
  constructor <;> linarith [interval.1, interval.2]

private theorem exp_twenty_three_seven_eighths :
    expOneLower ^ 24 / expEighthUpper ≤ Real.exp (191 / 8) ∧
      Real.exp (191 / 8) ≤ expOneUpper ^ 24 / expEighthLower := by
  have split : Real.exp (191 / 8) = Real.exp 24 / Real.exp (1 / 8) := by
    rw [show (191 / 8 : ℝ) = 24 - 1 / 8 by norm_num, Real.exp_sub]
  rw [split]
  have integer : expOneLower ^ 24 ≤ Real.exp 24 ∧ Real.exp 24 ≤ expOneUpper ^ 24 := by
    exact_mod_cast exp_nat_bounds 24
  have nonnegLower : 0 ≤ expOneLower ^ 24 := by norm_num [expOneLower]
  have nonnegUpper : 0 ≤ expOneUpper ^ 24 := by norm_num [expOneUpper]
  have posEighth := Real.exp_pos (1 / 8)
  constructor
  · exact (div_le_div_of_nonneg_left nonnegLower posEighth exp_eighth_bounds.2).trans
      (div_le_div_of_nonneg_right integer.1 posEighth.le)
  · exact (div_le_div_of_nonneg_right integer.2 posEighth.le).trans
      (div_le_div_of_nonneg_left nonnegUpper
        (by norm_num [expEighthLower]) exp_eighth_bounds.1)

theorem sigmoid_neg_four : sigmoidWordInterval 4 0x3c9357d1 := by
  unfold sigmoidWordInterval
  rw [show lowerMidpoint 0x3c9357d1 = (19312545 / 1073741824 : Rat) by kernel_decide,
      show upperMidpoint 0x3c9357d1 = (19312547 / 1073741824 : Rat) by kernel_decide]
  have interval : expOneLower ^ 4 ≤ Real.exp 4 ∧ Real.exp 4 ≤ expOneUpper ^ 4 := by
    exact_mod_cast exp_nat_bounds 4
  apply sigmoid_from_exp _ _ _ _ _ interval.1 interval.2 <;>
    norm_num [expOneLower, expOneUpper, expEighthLower, expEighthUpper]

theorem sigmoid_neg_twenty_three_seven_eighths : sigmoidWordInterval (191 / 8) 0x2e3c239c := by
  unfold sigmoidWordInterval
  rw [show lowerMidpoint 0x2e3c239c = (24659767 / 576460752303423488 : Rat) by kernel_decide,
      show upperMidpoint 0x2e3c239c = (24659769 / 576460752303423488 : Rat) by kernel_decide]
  apply sigmoid_from_exp _ _ _ _ _ exp_twenty_three_seven_eighths.1
    exp_twenty_three_seven_eighths.2 <;>
    norm_num [expOneLower, expOneUpper, expEighthLower, expEighthUpper]

theorem sigmoid_neg_twenty_four : sigmoidWordInterval 24 0x2e26083c := by
  unfold sigmoidWordInterval
  rw [show lowerMidpoint 0x2e26083c = (21762167 / 576460752303423488 : Rat) by kernel_decide,
      show upperMidpoint 0x2e26083c = (21762169 / 576460752303423488 : Rat) by kernel_decide]
  have interval : expOneLower ^ 24 ≤ Real.exp 24 ∧ Real.exp 24 ≤ expOneUpper ^ 24 := by
    exact_mod_cast exp_nat_bounds 24
  apply sigmoid_from_exp _ _ _ _ _ interval.1 interval.2 <;>
    norm_num [expOneLower, expOneUpper, expEighthLower, expEighthUpper]

theorem sigmoid_neg_thirty_two : sigmoidWordInterval 32 0x28642328 := by
  unfold sigmoidWordInterval
  rw [show lowerMidpoint 0x28642328 = (29902415 / 2361183241434822606848 : Rat) by kernel_decide,
      show upperMidpoint 0x28642328 = (29902417 / 2361183241434822606848 : Rat) by kernel_decide]
  have interval : expOneLower ^ 32 ≤ Real.exp 32 ∧ Real.exp 32 ≤ expOneUpper ^ 32 := by
    exact_mod_cast exp_nat_bounds 32
  apply sigmoid_from_exp _ _ _ _ _ interval.1 interval.2 <;>
    norm_num [expOneLower, expOneUpper, expEighthLower, expEighthUpper]

theorem sigmoid_zero : sigmoidWordInterval 0 0x3f000000 := by
  unfold sigmoidWordInterval
  rw [show lowerMidpoint 0x3f000000 = (33554431 / 67108864 : Rat) by kernel_decide,
      show upperMidpoint 0x3f000000 = (16777217 / 33554432 : Rat) by kernel_decide]
  norm_num

/-- Exact inputs and the FP32 word selected by nearest rounding of the real
sigmoid on each input used by the witness. -/
def sigmoidTable : List (Nat × Nat) :=
  [(0xc0800000, 0x3c9357d1), (0xc1bf0000, 0x2e3c239c),
   (0xc1c00000, 0x2e26083c), (0xc2000000, 0x28642328), (0, 0x3f000000)]

theorem table_lookup (input output : Nat) (listed : (input, output) ∈ sigmoidTable) :
    sigmoidTable.lookup input = some output := by
  simp [sigmoidTable] at listed
  rcases listed with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;>
    kernel_decide

theorem table_correct (input output : Nat) (listed : (input, output) ∈ sigmoidTable) :
    ∃ logit : Rat, (FP.Value.ofBits .fp32 input).toRat? = some logit ∧
      sigmoidWordInterval (-(logit : ℝ)) output := by
  simp [sigmoidTable] at listed
  rcases listed with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
  · refine ⟨-4, by kernel_decide, ?_⟩
    simpa using sigmoid_neg_four
  · refine ⟨-(191 / 8), by kernel_decide, ?_⟩
    simpa using sigmoid_neg_twenty_three_seven_eighths
  · refine ⟨-24, by kernel_decide, ?_⟩
    simpa using sigmoid_neg_twenty_four
  · refine ⟨-32, by kernel_decide, ?_⟩
    simpa using sigmoid_neg_thirty_two
  · refine ⟨0, by kernel_decide, ?_⟩
    simpa using sigmoid_zero

#axiomsClean sigmoid_neg_four
#axiomsClean sigmoid_neg_twenty_three_seven_eighths
#axiomsClean sigmoid_neg_twenty_four
#axiomsClean sigmoid_neg_thirty_two
#axiomsClean sigmoid_zero
#axiomsClean table_correct
#axiomsClean table_lookup

end
end VeriTile.Bench.Lemmas.MoEAuxGradient.GradientWitness
