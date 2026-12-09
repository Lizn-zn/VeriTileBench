import bench.tritonbench_g.softmax_triton1.Proofs.Real
import bench.support.FP.Lemmas.Numerics.Basic
import bench.support.FP.Lemmas.IndexBounds.RowMajor
import bench.support.FP.Lemmas.IntCast.NatInt
import bench.support.FP.Lemmas.Numerics.Sums

namespace VeriTile.Bench.Repairs.SoftmaxTriton1.RealModel
open VeriTile.Triton
noncomputable section

alias padded_sum_eq := VeriTile.Bench.Lemmas.Numerics.sum_fin_padded

/-- Reindex the active tile terms by exactly the logical columns. -/
theorem masked_sum_eq_logical (n B : Nat) (cover : n ≤ B) (xs : Fin B → ℝ) :
    (∑ j : Fin B, if j.val < n then Real.exp (xs j) else 0) =
      ∑ j : Fin n, Real.exp (xs (Fin.castLE cover j)) := by
  classical
  let f : Nat → ℝ := fun j => if hj : j < B then Real.exp (xs ⟨j, hj⟩) else 0
  calc
    _ = ∑ j ∈ Finset.range n, f j := by
      convert padded_sum_eq n B cover f using 1
      apply Finset.sum_congr rfl
      intro j _
      simp only [f, dif_pos j.isLt]
    _ = _ := by
      rw [← Fin.sum_univ_eq_sum_range]
      apply Finset.sum_congr rfl
      intro j _
      simp only [f, dif_pos (lt_of_lt_of_le j.isLt cover)]
      rfl

/-- Independent mathematical softmax; B does not occur in its formula. -/
def formula (n _B : Nat) (xs : Nat → ℝ) (i : Nat) : ℝ :=
  Real.exp (xs i) / ∑ j ∈ Finset.range n, Real.exp (xs j)

end
end VeriTile.Bench.Repairs.SoftmaxTriton1.RealModel
