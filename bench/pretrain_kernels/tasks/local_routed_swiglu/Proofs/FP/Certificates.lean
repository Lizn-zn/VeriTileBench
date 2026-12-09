import Mathlib.Analysis.Complex.Exponential
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import VeriTile.Triton.Float.ScalarOps
import VeriTile.Meta.StatementAudit
import bench.support.FP.PortTable

namespace VeriTile.Triton.FP.RoutedSwiGLU
open VeriTile Triton
open scoped BigOperators
noncomputable section

def sigmoidOne : FP.Value .fp32 := FP.Value.ofBits .fp32 0x3f3b26a8

theorem sigmoid_word : sigmoidOne.toRat? = some (1533141/2097152) := by kernel_decide

theorem sigmoid_midpoints :
    |(1 : ℝ)/(1+Real.exp (-1)) - (1533141/2097152)| < 1/33554432 := by
  have expBound := Real.exp_bound (x:=(-1 : ℝ)) (n:=12) (by norm_num) (by decide)
  have polynomial : (∑ k ∈ Finset.range 12, (-1 : ℝ)^k/k.factorial) = (1468457/3991680) := by
    norm_num [Finset.sum_range_succ,Nat.factorial]
  rw [polynomial] at expBound
  have bound : |Real.exp (-1)-(1468457/3991680)| ≤ (13/5748019200) := by
    norm_num [Nat.factorial] at expBound ⊢
    exact expBound
  have range := abs_le.mp bound
  have positive : (0 : ℝ) < 1+Real.exp (-1) :=
    add_pos_of_pos_of_nonneg (by norm_num) (Real.exp_pos _).le
  have lower : ((1533141/2097152)-1/33554432 : ℝ) < 1/(1+Real.exp (-1)) := by
    apply (lt_div_iff₀ positive).2
    linarith only [range.1,range.2]
  have upper : (1 : ℝ)/(1+Real.exp (-1)) < (1533141/2097152)+1/33554432 := by
    apply (div_lt_iff₀ positive).2
    linarith only [range.1,range.2]
  exact abs_lt.mpr ⟨by linarith only [lower],by linarith only [upper]⟩

#axiomsClean sigmoid_word
#axiomsClean sigmoid_midpoints
end
end VeriTile.Triton.FP.RoutedSwiGLU
