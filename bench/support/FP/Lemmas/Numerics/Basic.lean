import Mathlib.Tactic

/-! Small facts about `Option`, lists, `Fin 1` and shared-memory capacity literals. -/
namespace VeriTile.Bench.Lemmas.Numerics

set_option maxHeartbeats 2000000 in
set_option linter.unusedSimpArgs false in
theorem flatMap_length_const {α β : Type} (l : List α) (f : α → List β)
    (k : Nat) (h : ∀ a ∈ l, (f a).length = k) : (l.flatMap f).length = l.length*k := by
  induction l with
  | nil => simp
  | cons a l ih =>
    simp only [List.flatMap_cons, List.length_append, List.length_cons]
    rw [h a (by simp), ih (by intro a ha; exact h a (by simp [ha]))]
    simp [Nat.add_mul, Nat.add_comm]

theorem shared_memory_fit_24704 : (24704:Nat)≤163840 := by decide

theorem shared_memory_fit_131076 : (131076:Nat)≤163840 := by decide

set_option maxHeartbeats 8000000 in
set_option maxRecDepth 28000 in
set_option linter.unusedSimpArgs false in
theorem fin_one_eq_zero (i : Fin 1) : i = 0 := Subsingleton.elim _ _

open VeriTile in
set_option maxHeartbeats 3000000 in
set_option maxRecDepth 20000 in
set_option linter.unusedSimpArgs false in
theorem option_max_eq_sup (a b : WithBot ℝ) :
    @max (Option ℝ) Option.instMax a b = a ⊔ b := by
  cases a <;> cases b <;> rfl

set_option maxHeartbeats 5000000 in
theorem option_map₂_add_comm (a b : Option ℝ) :
    Option.map₂ (fun x y => x + y) a b = Option.map₂ (fun x y => x + y) b a :=
  Option.map₂_comm add_comm

end VeriTile.Bench.Lemmas.Numerics
