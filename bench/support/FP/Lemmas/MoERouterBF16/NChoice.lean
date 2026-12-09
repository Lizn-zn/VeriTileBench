import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Rounded.Model
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
/-! The routing choice in the backend that never rounds: with every remaining
score equal to `1/2` and the already selected experts masked by `-∞`, the
largest score is `1/2` and its leftmost position is the next expert. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single (back)
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 5000000

theorem foldl_max_const (c : ℝ) (l : List Ext) (x : Ext) (hx : x = .fin c ∨ x = .negInf)
    (h : ∀ y ∈ l, y = .fin c ∨ y = .negInf) (present : x = .fin c ∨ Ext.fin c ∈ l) :
    l.foldl Ext.maxNum x = .fin c := by
  induction l generalizing x with
  | nil =>
    rcases present with rfl | m
    · rfl
    · cases m
  | cons y ys ih =>
    have hy := h y (List.mem_cons_self ..)
    have rest := fun z hz => h z (List.mem_cons_of_mem _ hz)
    rw [List.foldl_cons]
    rcases hx with rfl | rfl
    · have step : Ext.maxNum (.fin c) y = .fin c := by
        rcases hy with rfl | rfl <;> simp [Ext.maxNum, Ext.lt]
      rw [step]
      exact ih _ (Or.inl rfl) rest (Or.inl rfl)
    · rcases hy with rfl | rfl
      · have step : Ext.maxNum .negInf (.fin c) = .fin c := by simp [Ext.maxNum, Ext.lt]
        rw [step]
        exact ih _ (Or.inl rfl) rest (Or.inl rfl)
      · have step : Ext.maxNum .negInf .negInf = .negInf := by simp [Ext.maxNum, Ext.lt]
        rw [step]
        refine ih _ (Or.inr rfl) rest ?_
        rcases present with e | m
        · cases e
        · rcases List.mem_cons.mp m with e | m
          · cases e
          · exact Or.inr m

/-- The row of remaining scores as a list. -/
def routeRow (slot : Nat) : List Ext := (List.finRange 128).map (routeWord slot)

theorem routeRow_get (slot i : Nat) (h : i < (routeRow slot).length) :
    (routeRow slot)[i] = if i < slot then inf32 else half32 := by
  simp [routeRow, routeWord]

theorem routeRow_values (slot : Nat) : ∀ y ∈ routeRow slot, y = Ext.fin (1 / 2) ∨ y = Ext.negInf := by
  intro y hy
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hy
  unfold routeWord
  split_ifs
  · exact Or.inr rfl
  · exact Or.inl rfl

theorem routeRow_present (slot : Nat) (inside : slot < 6) : Ext.fin (1 / 2) ∈ routeRow slot := by
  refine List.mem_map.mpr ⟨⟨slot, by omega⟩, List.mem_finRange _, ?_⟩
  simp [routeWord]

theorem routeRow_max (slot : Nat) (inside : slot < 6) (empty : Ext) :
    pickFold Ext.maxNum empty (routeRow slot) = Ext.fin (1 / 2) := by
  have values := routeRow_values slot
  have present := routeRow_present slot inside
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
    (routeRow slot).findIdx? (fun x => x.eq (Ext.fin (1 / 2))) = some slot := by
  have len : (routeRow slot).length = 128 := by simp [routeRow]
  rw [List.findIdx?_eq_some_iff_getElem]
  refine ⟨by rw [len]; omega, ?_, ?_⟩
  · rw [routeRow_get, if_neg (Nat.lt_irrefl _)]
    simp [Ext.eq]
  · intro j earlier
    rw [routeRow_get, if_pos earlier]
    simp [Ext.eq]

theorem exact_indexed (rest : Algebra Ext) (precision : Option ComputeDType)
    (slot : Nat) (inside : slot<6) :
    (profile rest).indexedMax precision .real (shape:=[16,128]) 1 (remainingWords slot)=
      some (fun _=>value32 half32,fun _=>slot) := by
  have best := routeRow_max slot inside Ext.nan
  have index := routeRow_index slot inside
  show some ((fun _ : TileIndex [16] => pickFold Ext.maxNum Ext.nan (routeRow slot)),
    (fun _ : TileIndex [16] => ((routeRow slot).findIdx?
      (fun x => x.eq (pickFold Ext.maxNum Ext.nan (routeRow slot)))).getD 0)) = _
  rw [best, index]
  rfl

theorem exact_maximum (rest : Algebra Ext) (precision : Option ComputeDType) (slot : Nat) (inside : slot<6) :
    (profile rest).reduceMax precision (shape:=[16,128]) 1 Bool.false (remainingWords slot)=
      fun _=>value32 half32 := by
  funext j
  show pickFold Ext.maxNum Ext.negInf (routeRow slot) = _
  exact routeRow_max slot inside _

theorem remove_selected (slot : Nat) (j : Fin 128) :
    (if j.val=slot then inf32 else routeWord slot j)=routeWord (slot+1) j := by
  by_cases chosen : j.val=slot
  · have masked : j.val<slot+1 := by omega
    simp only [chosen,if_true,routeWord]
    rw [if_pos (Nat.lt_succ_self slot)]
  · have same : j.val<slot ↔ j.val<slot+1 := by omega
    simp only [if_neg chosen,routeWord,same]

end
end VeriTile.Triton.FP.MoETopKRenorm.OnN

