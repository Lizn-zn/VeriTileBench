import Mathlib.Tactic

/-! Reindexing of finite sums, padded sums and sums lifted to `WithBot ℝ`. -/
namespace VeriTile.Bench.Lemmas.Numerics

set_option maxHeartbeats 4000000 in
theorem filterMap_sum_eq_getD_sum (xs : List (Option α)) (f : α → Int) :
    ((xs.filterMap id).map f).sum = (xs.map (fun x => (x.map f).getD 0)).sum := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases x <;> simpa only [List.filterMap_cons, id_eq, Option.map_none, Option.map_some,
      Option.getD_none, Option.getD_some, List.map_cons, List.sum_cons, zero_add,
      add_right_inj] using ih

theorem sum_range128_pad96 (f : Nat → ℝ) :
    (Finset.range 128).sum (fun d => if d<96 then f d else 0)=(Finset.range 96).sum f := by
  have hr : 128=96+32 := rfl
  rw [hr,Finset.sum_range_add]
  have hfirst : (∑ d∈Finset.range 96, if d<96 then f d else 0)=∑ d∈Finset.range 96, f d := by
    apply Finset.sum_congr rfl
    intro d hd
    simp [Finset.mem_range.mp hd]
  have hlast : (∑ d∈Finset.range 32, if 96+d<96 then f (96+d) else 0)=0 := by simp
  simpa [hfirst,hlast]

open Finset in
set_option maxHeartbeats 2000000 in
theorem sum_fin_blocks_lanes (BLOCK c : Nat) (hBLOCK : 0 < BLOCK) (H : Nat → ℝ) :
    (∑ b : Fin c, ∑ j : Fin BLOCK, H (b.val * BLOCK + j.val)) = ∑ k : Fin (c * BLOCK), H k.val := by
  rw [← Fintype.sum_prod_type']
  apply Finset.sum_nbij' (i := fun p : Fin c × Fin BLOCK => (⟨p.1.val * BLOCK + p.2.val, by
        have h1 := p.1.isLt; have h2 := p.2.isLt
        calc p.1.val * BLOCK + p.2.val < p.1.val * BLOCK + BLOCK := by omega
          _ = (p.1.val + 1) * BLOCK := by ring
          _ ≤ c * BLOCK := Nat.mul_le_mul_right _ (by omega)⟩ : Fin (c*BLOCK)))
    (j := fun k : Fin (c*BLOCK) => (⟨k.val / BLOCK,
        (Nat.div_lt_iff_lt_mul hBLOCK).mpr (by have := k.isLt; omega)⟩, ⟨k.val % BLOCK, Nat.mod_lt _ hBLOCK⟩))
  · intro p _; simp
  · intro k _; simp
  · intro p _
    apply Prod.ext
    · apply Fin.ext; show (p.1.val * BLOCK + p.2.val) / BLOCK = p.1.val
      rw [Nat.mul_comm p.1.val BLOCK, Nat.mul_add_div hBLOCK, Nat.div_eq_of_lt p.2.isLt, Nat.add_zero]
    · apply Fin.ext; show (p.1.val * BLOCK + p.2.val) % BLOCK = p.2.val
      rw [Nat.mul_comm p.1.val BLOCK, Nat.mul_add_mod, Nat.mod_eq_of_lt p.2.isLt]
  · intro k _; apply Fin.ext; show (k.val / BLOCK) * BLOCK + k.val % BLOCK = k.val
    rw [Nat.mul_comm (k.val / BLOCK) BLOCK]; exact Nat.div_add_mod k.val BLOCK
  · intro p _; rfl

set_option maxHeartbeats 5000000 in
set_option maxRecDepth 30000 in
theorem sum_range_blocks (f : Nat → ℝ) (blocks width : Nat) :
    (∑ b∈Finset.range blocks, ∑ k : Fin width,f (b*width+k.val))=
      ∑ k∈Finset.range (blocks*width),f k := by
  induction blocks with
  | zero => simp
  | succ b ih =>
    rw [Finset.sum_range_succ,ih,Nat.succ_mul,Finset.sum_range_add]
    rw [Fin.sum_univ_eq_sum_range (fun k => f (b*width+k)) width]

theorem withBot_sum_mul_some {n : Nat} (f g : Fin n → ℝ) :
    (@Finset.sum (Fin n) (WithBot ℝ) _ Finset.univ fun e =>
        Option.map₂ (fun x y : ℝ => x * y) (some (f e)) (some (g e)))
      = some (∑ e : Fin n, f e * g e) := by
  rw [show (@Finset.sum (Fin n) (WithBot ℝ) _ Finset.univ fun e =>
        Option.map₂ (fun x y : ℝ => x * y) (some (f e)) (some (g e)))
      = (@Finset.sum (Fin n) (WithBot ℝ) _ Finset.univ fun e =>
          (some (f e * g e) : WithBot ℝ)) from Finset.sum_congr rfl fun e _ => by simp]
  show (Finset.univ.sum fun e => ((f e * g e : ℝ) : WithBot ℝ)) = _
  rw [← WithBot.coe_sum]
  rfl

theorem sum_fin_padded (n B : Nat) (cover : n≤B) (f : Nat → ℝ) :
    (∑ j : Fin B, if j.val<n then f j.val else 0)=∑ j ∈ Finset.range n, f j := by
  rw [Fin.sum_univ_eq_sum_range (fun j => if j<n then f j else 0)]
  calc
    (∑ j ∈ Finset.range B, if j<n then f j else 0)=
        ∑ j ∈ Finset.range n, if j<n then f j else 0 := by
      symm
      exact Finset.sum_subset (Finset.range_mono cover) (by
        intro j _ outside
        simp only [Finset.mem_range] at outside
        simp [outside])
    _=∑ j ∈ Finset.range n, f j := Finset.sum_congr rfl (by
      intro j hj
      exact if_pos (Finset.mem_range.mp hj))

set_option maxHeartbeats 3000000 in
set_option maxRecDepth 18000 in
set_option linter.unusedSimpArgs false in
theorem withBot_sum_some_apply {n : Nat} (f : Fin n → ℝ) :
    (@Finset.sum (Fin n) (WithBot ℝ) _ Finset.univ fun e => (some (f e) : WithBot ℝ)) = some (∑ e : Fin n, f e) := by
  show (Finset.univ.sum fun e => ((f e : ℝ) : WithBot ℝ)) = _
  rw [← WithBot.coe_sum]
  rfl

open scoped BigOperators in
set_option maxHeartbeats 800000 in
theorem exp_neg_mul_exp_sub (a b : ℝ) :
    Real.exp (-a) * Real.exp (a - b) = Real.exp (-b) := by
  rw [← Real.exp_add]
  congr 1
  ring

set_option maxHeartbeats 3000000 in
set_option maxRecDepth 16000 in
set_option linter.unusedSimpArgs false in
theorem withBot_sum_some {N : Nat} (g : Fin N → ℝ) :
    @Finset.sum (Fin N) (WithBot ℝ) _ Finset.univ (fun k => (some (g k) : WithBot ℝ))
      = some (Finset.univ.sum g) := by
  show (Finset.univ.sum fun k => ((g k : ℝ) : WithBot ℝ)) = ((Finset.univ.sum g : ℝ) : WithBot ℝ)
  exact (WithBot.coe_sum Finset.univ g).symm

open VeriTile in
set_option maxRecDepth 16000 in
set_option maxHeartbeats 4000000 in
set_option linter.unusedSimpArgs false in
theorem list_range_map_sum (f : Nat → ℝ) (n : Nat) :
    ((List.range n).map f).sum=∑ i∈Finset.range n, f i := by
  induction n with
  | zero => simp
  | succ n ih => simp [List.range_succ,Finset.sum_range_succ,ih]

end VeriTile.Bench.Lemmas.Numerics
