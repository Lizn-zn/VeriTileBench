import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
set_option autoImplicit false
/-! The routing choice in the backend that never rounds: with every remaining
score equal to `1/2` and the already selected experts masked by `-∞`, the
largest score is `1/2` and its leftmost position is the next expert. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 5000000

alias foldl_max_const := VeriTile.Triton.FP.MoETopKRenorm.OnN.foldl_max_const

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
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

