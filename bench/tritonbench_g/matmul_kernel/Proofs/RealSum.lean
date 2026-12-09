import bench.tritonbench_g.matmul_kernel.Proofs.Source
import bench.support.FP.Lemmas.Numerics.Basic
import bench.support.FP.Lemmas.IntCast.BitVec
import bench.support.FP.Lemmas.IndexBounds.RowMajor
import bench.support.FP.Lemmas.IntCast.NatInt
namespace VeriTile.Bench.Repairs.MatmulKernel.RealSum


def sum (f : Nat → ℝ) : Nat → ℝ
  | 0 => 0
  | n+1 => sum f n + f n

theorem sum_congr (f g : Nat → ℝ) (n : Nat) (h : ∀ k, k<n → f k=g k) :
    sum f n=sum g n := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [sum, ih (fun k hk => h k (by omega)), h n (by omega)]

theorem fin_fold (f : Nat → ℝ) (n : Nat) (z : ℝ) :
    (List.finRange n).foldl (fun t i => t+f i.val) z=z+sum f n := by
  induction n with
  | zero => simp [sum]
  | succ n ih => simp [List.finRange_succ_last, List.foldl_append, List.foldl_map, ih, sum, add_assoc]

theorem sum_add (f : Nat → ℝ) (a b : Nat) :
    sum f (a+b)=sum f a+sum (fun k => f (a+k)) b := by
  induction b with
  | zero => simp [sum]
  | succ b ih => simp [sum, ih, Nat.add_assoc, add_assoc]

theorem sum_padding (f : Nat → ℝ) (K n : Nat) :
    sum (fun k => if k<K then f k else 0) n=sum f (min K n) := by
  induction n with
  | zero => simp [sum]
  | succ n ih =>
    by_cases hn : n<K
    · have hmin : min K n=n := Nat.min_eq_right (by omega)
      have hnext : min K (n+1)=n+1 := Nat.min_eq_right (by omega)
      simp [sum, ih, hn, hmin, hnext]
    · have hmin : min K n=K := Nat.min_eq_left (by omega)
      have hnext : min K (n+1)=K := Nat.min_eq_left (by omega)
      simp [sum, ih, hn, hmin, hnext]

def chunks (f : Nat → ℝ) (B : Nat) : Nat → ℝ
  | 0 => 0
  | n+1 => chunks f B n+sum (fun k => f (n*B+k)) B

theorem chunks_eq (f : Nat → ℝ) (B n : Nat) : chunks f B n=sum f (n*B) := by
  induction n with
  | zero => simp [chunks, sum]
  | succ n ih => simp only [chunks, ih, Nat.succ_mul, sum_add]

alias ceil_cover := VeriTile.Bench.Lemmas.IndexBounds.le_ceil_div_mul

alias ceil_exact := VeriTile.Bench.Lemmas.IndexBounds.eq_ceil_div_mul_of_mod_eq_zero

#axiomsClean sum_congr
#axiomsClean fin_fold
#axiomsClean sum_add
#axiomsClean sum_padding
#axiomsClean chunks_eq
#axiomsClean ceil_cover
#axiomsClean ceil_exact
theorem sum_finset (f : Nat → ℝ) (n : Nat) : sum f n=∑ k∈Finset.range n,f k := by
  induction n with
  | zero => simp [sum]
  | succ n ih => simp [sum,ih,Finset.sum_range_succ]
end VeriTile.Bench.Repairs.MatmulKernel.RealSum
