import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GScore
import bench.support.FP.Lemmas.MoERouterBF16.NChoice

/-! The routing choice in the backend that never rounds: with every remaining
score equal to `1/2` and the already selected experts masked by `-∞`, the
largest score is `1/2` and its leftmost position is the next expert. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single (back)
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 5000000

alias foldl_max_const := VeriTile.Triton.FP.MoETopKRenorm.OnN.foldl_max_const

/-- A row of values `lo`, `hi` and `-∞` that contains `hi` has maximum `hi`. -/
theorem foldl_max_two (lo hi : ℝ) (order : lo < hi) (l : List Ext) (x : Ext)
    (hx : x = .fin lo ∨ x = .fin hi ∨ x = .negInf)
    (h : ∀ y ∈ l, y = .fin lo ∨ y = .fin hi ∨ y = .negInf) (present : x = .fin hi ∨ Ext.fin hi ∈ l) :
    l.foldl Ext.maxNum x = .fin hi := by
  have never : ¬ hi < lo := not_lt.mpr order.le
  induction l generalizing x with
  | nil =>
    rcases present with rfl | m
    · rfl
    · cases m
  | cons y ys ih =>
    have hy := h y (List.mem_cons_self ..)
    have rest := fun z hz => h z (List.mem_cons_of_mem _ hz)
    rw [List.foldl_cons]
    rcases present with e | m
    · subst e
      have step : Ext.maxNum (.fin hi) y = .fin hi := by
        rcases hy with rfl | rfl | rfl <;> simp [Ext.maxNum, Ext.lt, never]
      rw [step]
      exact ih _ (Or.inr (Or.inl rfl)) rest (Or.inl rfl)
    · rcases List.mem_cons.mp m with e | m'
      · subst e
        have step : Ext.maxNum x (.fin hi) = .fin hi := by
          rcases hx with rfl | rfl | rfl <;> simp [Ext.maxNum, Ext.lt, order]
        rw [step]
        exact ih _ (Or.inr (Or.inl rfl)) rest (Or.inl rfl)
      · have stays : Ext.maxNum x y = .fin lo ∨ Ext.maxNum x y = .fin hi ∨ Ext.maxNum x y = .negInf := by
          rcases hx with rfl | rfl | rfl <;> rcases hy with rfl | rfl | rfl <;>
            simp [Ext.maxNum, Ext.lt, order, never]
        exact ih _ stays rest (Or.inr m')

/-- The row of remaining scores as a list. -/
def routeRow (slot : Nat) : List Ext := (List.finRange 128).map (routeWord slot)

theorem routeRow_get (slot i : Nat) (h : i < (routeRow slot).length) :
    (routeRow slot)[i] = if i = 5 then (if slot = 0 then one32 else inf32)
      else if i + 1 < slot then inf32 else half32 := by
  simp [routeRow, routeWord]

theorem routeRow_max (slot : Nat) (inside : slot < 6) (empty : Ext) :
    pickFold Ext.maxNum empty (routeRow slot) = topWord slot := by
  have mem : ∀ y ∈ routeRow slot, ∃ k : Fin 128, routeWord slot k = y := by
    intro y hy
    obtain ⟨k, -, e⟩ := List.mem_map.mp hy
    exact ⟨k, e⟩
  by_cases first : slot = 0
  · subst slot
    have values : ∀ y ∈ routeRow 0, y = Ext.fin (1 / 2) ∨ y = Ext.fin 1 ∨ y = Ext.negInf := by
      intro y hy
      obtain ⟨k, rfl⟩ := mem y hy
      unfold routeWord
      split_ifs <;> simp [inf32, half32]
    have present : Ext.fin 1 ∈ routeRow 0 :=
      List.mem_map.mpr ⟨⟨5, by decide⟩, List.mem_finRange _, by simp [routeWord]⟩
    have top : topWord 0 = Ext.fin 1 := by simp [topWord, topReal]
    rw [top]
    generalize routeRow 0 = l at values present
    cases l with
    | nil => cases present
    | cons x xs =>
      show xs.foldl Ext.maxNum x = _
      refine foldl_max_two (1 / 2) 1 (by norm_num) xs x (values x (List.mem_cons_self ..))
        (fun y hy => values y (List.mem_cons_of_mem _ hy)) ?_
      rcases List.mem_cons.mp present with e | m
      · exact Or.inl e.symm
      · exact Or.inr m
  · have values : ∀ y ∈ routeRow slot, y = Ext.fin (1 / 2) ∨ y = Ext.negInf := by
      intro y hy
      obtain ⟨k, rfl⟩ := mem y hy
      unfold routeWord
      split_ifs <;> simp [inf32, half32]
    have present : Ext.fin (1 / 2) ∈ routeRow slot :=
      List.mem_map.mpr ⟨⟨slot - 1, by omega⟩, List.mem_finRange _, by
        simp only [routeWord]
        rw [if_neg (by show slot - 1 ≠ 5; omega), if_neg (by show ¬ slot - 1 + 1 < slot; omega)]⟩
    have top : topWord slot = Ext.fin (1 / 2) := by simp [topWord, topReal, first]
    rw [top]
    generalize routeRow slot = l at values present
    cases l with
    | nil => cases present
    | cons x xs =>
      show xs.foldl Ext.maxNum x = _
      refine foldl_max_const _ xs x (values x (List.mem_cons_self ..))
        (fun y hy => values y (List.mem_cons_of_mem _ hy)) ?_
      rcases List.mem_cons.mp present with e | m
      · exact Or.inl e.symm
      · exact Or.inr m

theorem routeRow_index (slot : Nat) (inside : slot < 6) :
    (routeRow slot).findIdx? (fun x => x.eq (topWord slot)) = some (pick slot) := by
  have len : (routeRow slot).length = 128 := by simp [routeRow]
  rw [List.findIdx?_eq_some_iff_getElem]
  by_cases first : slot = 0
  · subst slot
    refine ⟨by rw [len]; decide, ?_, ?_⟩
    · rw [routeRow_get]; simp [pick, topWord, topReal, Ext.eq]
    · intro j earlier
      have small : j < 5 := by simpa [pick] using earlier
      rw [routeRow_get, if_neg (by omega), if_neg (by omega)]
      simp [topWord, topReal, Ext.eq]
  · have p : pick slot = slot - 1 := by simp [pick, first]
    rw [p]
    refine ⟨by rw [len]; omega, ?_, ?_⟩
    · rw [routeRow_get, if_neg (by omega), if_neg (by omega)]
      simp [topWord, topReal, first, Ext.eq]
    · intro j earlier
      rw [routeRow_get, if_neg (by omega), if_pos (by omega)]
      simp [topWord, topReal, first, Ext.eq, inf32]

attribute [local irreducible] routeWord pickFold List.finRange in
theorem exact_indexed (rest : Algebra Ext) (precision : Option ComputeDType)
    (slot : Nat) (inside : slot<6) :
    (profile rest).indexedMax precision .real (shape:=[16,128]) 1 (remainingWords slot)=
      some (fun _=>value32 (topWord slot),fun _=>pick slot) := by
  have best := routeRow_max slot inside Ext.nan
  have index := routeRow_index slot inside
  show some ((fun _ : TileIndex [16] => pickFold Ext.maxNum Ext.nan (routeRow slot)),
    (fun _ : TileIndex [16] => ((routeRow slot).findIdx?
      (fun x => x.eq (pickFold Ext.maxNum Ext.nan (routeRow slot)))).getD 0)) = _
  rw [best, index]
  rfl

attribute [local irreducible] routeWord pickFold List.finRange in
theorem exact_maximum (rest : Algebra Ext) (precision : Option ComputeDType) (slot : Nat) (inside : slot<6) :
    (profile rest).reduceMax precision (shape:=[16,128]) 1 Bool.false (remainingWords slot)=
      fun _=>value32 (topWord slot) := by
  funext j
  show pickFold Ext.maxNum Ext.negInf (routeRow slot) = _
  exact routeRow_max slot inside _

theorem remove_selected (slot : Nat) (j : Fin 128) :
    (if j.val=pick slot then inf32 else routeWord slot j)=routeWord (slot+1) j := by
  unfold pick routeWord
  by_cases z : slot = 0
  · subst slot
    by_cases h : j.val = 5 <;> simp [h]
  · by_cases h5 : j.val = 5
    · simp [h5, z]
    · by_cases hp : j.val = slot - 1
      · simp [z, hp] <;> omega
      · have same : j.val + 1 < slot ↔ j.val + 1 < slot + 1 := by omega
        simp [z, h5, hp, same]

end
end VeriTile.Triton.FP.GroupedMoE.OnG
