import Mathlib.Analysis.Complex.Exponential
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import VeriTile.Triton.Float.ScalarOps
import VeriTile.Meta.StatementAudit

namespace VeriTile.Triton.FP.BF16AttentionSoftmax
open VeriTile Triton
open scoped BigOperators
noncomputable section
set_option maxRecDepth 6000
set_option maxHeartbeats 11000000

theorem exp_eighth (x : ℝ) : Real.exp x = (Real.exp (x/8))^8 := by
  rw [← Real.exp_nat_mul]
  congr 1
  ring

theorem enclose_exp (x lo hi : ℝ) (nonneg : 0≤lo)
    (lo_le : lo≤Real.exp (x/8)) (le_hi : Real.exp (x/8)≤hi) :
    lo^8≤Real.exp x ∧ Real.exp x≤hi^8 := by
  rw [exp_eighth]
  exact ⟨pow_le_pow_left₀ nonneg lo_le _,pow_le_pow_left₀ (Real.exp_pos _).le le_hi _⟩

theorem negative_exp_bound :
    (21579907/33554432) < Real.exp (-(113/256)) ∧
    Real.exp (-(113/256)) < (21579909/33554432) := by
  have approximation := Real.exp_bound (x:=(((-(113/256)) : ℝ)/8)) (n:=14) (by norm_num) (by decide)
  have polynomial : (∑ k ∈ Finset.range 14, (((-(113/256)) : ℝ)/8)^k/k.factorial) = (115884166146587952564051406625459274028530414129833/122457852034171357794800936178766682701639660339200) := by
    norm_num [Finset.sum_range_succ,Nat.factorial]
  rw [polynomial] at approximation
  have bound : |Real.exp (((-(113/256)) : ℝ)/8)-(115884166146587952564051406625459274028530414129833/122457852034171357794800936178766682701639660339200)| ≤ (55347525466347647961440563489/1858080223540774411530488168368633034342211410987141038080) := by
    norm_num [Nat.factorial] at approximation ⊢
    exact approximation
  have interval := abs_le.mp bound
  have lower : ((799243738900331820643182835320717973414131032179371827441/844581919791261096150221894713015015610096095903245926400) : ℝ) ≤ Real.exp (((-(113/256)) : ℝ)/8) := by linarith only [interval.1]
  have upper : Real.exp (((-(113/256)) : ℝ)/8) ≤ (8791681127903650027075011189081372962218917833587495736741/9290401117703872057652440841843165171711057054935705190400) := by linarith only [interval.2]
  have final := enclose_exp _ _ _ (by norm_num : (0 : ℝ) ≤ (799243738900331820643182835320717973414131032179371827441/844581919791261096150221894713015015610096095903245926400)) lower upper
  exact ⟨(by norm_num : ((21579907/33554432) : ℝ)<(799243738900331820643182835320717973414131032179371827441/844581919791261096150221894713015015610096095903245926400)^8).trans_le final.1,
    final.2.trans_lt (by norm_num : ((8791681127903650027075011189081372962218917833587495736741/9290401117703872057652440841843165171711057054935705190400) : ℝ)^8<(21579909/33554432))⟩

def lowScore := FP.Value.ofBits .fp32 0xbee20000
def lowExp := FP.Value.ofBits .fp32 0x3f24a442

theorem low_score_bits : lowScore.toRat? = some (-(113/256)) := by decide +kernel
theorem low_exp_bits : lowExp.toRat? = some (5394977/8388608) := by decide +kernel

#axiomsClean negative_exp_bound
end
end VeriTile.Triton.FP.BF16AttentionSoftmax
