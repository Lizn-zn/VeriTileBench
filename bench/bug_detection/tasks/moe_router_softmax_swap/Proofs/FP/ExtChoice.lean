import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtScores

/-! The routing choice when every remaining score is the same constant: the
largest score is that constant and its leftmost position is the next expert. -/
namespace VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt (profile value32 inf32 foldl_max_const)
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 5000000

def routeWord (candidate : Bool) (slot : Nat) (col : Fin 128) : Ext :=
  if col.val<slot then inf32 else uniformScore candidate

def remainingWords (candidate : Bool) (slot : Nat) : Values Ext .real [16,128] :=
  fun i=>value32 (routeWord candidate slot i.2.1)

def routeRow (candidate : Bool) (slot : Nat) : List Ext := (List.finRange 128).map (routeWord candidate slot)

theorem routeRow_get (candidate : Bool) (slot i : Nat) (h : i < (routeRow candidate slot).length) :
    (routeRow candidate slot)[i] = if i < slot then inf32 else uniformScore candidate := by
  simp [routeRow, routeWord]

theorem routeRow_values (candidate : Bool) (slot : Nat) :
    ∀ y ∈ routeRow candidate slot, y = Ext.fin (scoreReal candidate) ∨ y = Ext.negInf := by
  intro y hy
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hy
  unfold routeWord
  split_ifs
  · exact Or.inr rfl
  · exact Or.inl rfl

theorem routeRow_present (candidate : Bool) (slot : Nat) (inside : slot < 6) :
    Ext.fin (scoreReal candidate) ∈ routeRow candidate slot := by
  refine List.mem_map.mpr ⟨⟨slot, by omega⟩, List.mem_finRange _, ?_⟩
  simp [routeWord, uniformScore]

theorem routeRow_max (candidate : Bool) (slot : Nat) (inside : slot < 6) (empty : Ext) :
    pickFold Ext.maxNum empty (routeRow candidate slot) = Ext.fin (scoreReal candidate) := by
  have values := routeRow_values candidate slot
  have present := routeRow_present candidate slot inside
  generalize routeRow candidate slot = l at values present
  cases l with
  | nil => cases present
  | cons x xs =>
    show xs.foldl Ext.maxNum x = _
    refine foldl_max_const _ xs x (values x (List.mem_cons_self ..))
      (fun y hy => values y (List.mem_cons_of_mem _ hy)) ?_
    rcases List.mem_cons.mp present with e | m
    · exact Or.inl e.symm
    · exact Or.inr m

theorem routeRow_index (candidate : Bool) (slot : Nat) (inside : slot < 6) :
    (routeRow candidate slot).findIdx? (fun x => x.eq (Ext.fin (scoreReal candidate))) = some slot := by
  have len : (routeRow candidate slot).length = 128 := by simp [routeRow]
  rw [List.findIdx?_eq_some_iff_getElem]
  refine ⟨by rw [len]; omega, ?_, ?_⟩
  · rw [routeRow_get, if_neg (Nat.lt_irrefl _)]
    simp [Ext.eq, uniformScore]
  · intro j earlier
    rw [routeRow_get, if_pos earlier]
    simp [Ext.eq]

theorem exact_indexed (rest : Algebra Ext) (candidate : Bool) (precision : Option ComputeDType)
    (slot : Nat) (inside : slot<6) :
    (model rest).indexedMax precision .real (shape:=[16,128]) 1 (remainingWords candidate slot)=
      some (fun _=>value32 (uniformScore candidate),fun _=>slot) := by
  have best := routeRow_max candidate slot inside Ext.nan
  have index := routeRow_index candidate slot inside
  show some ((fun _ : TileIndex [16] => pickFold Ext.maxNum Ext.nan (routeRow candidate slot)),
    (fun _ : TileIndex [16] => ((routeRow candidate slot).findIdx?
      (fun x => x.eq (pickFold Ext.maxNum Ext.nan (routeRow candidate slot)))).getD 0)) = _
  rw [best, index]
  rfl

theorem exact_maximum (rest : Algebra Ext) (candidate : Bool) (precision : Option ComputeDType)
    (slot : Nat) (inside : slot<6) :
    (model rest).reduceMax precision (shape:=[16,128]) 1 Bool.false (remainingWords candidate slot)=
      fun _=>value32 (uniformScore candidate) := by
  funext j
  show pickFold Ext.maxNum Ext.negInf (routeRow candidate slot) = _
  exact routeRow_max candidate slot inside _

theorem remove_selected (candidate : Bool) (slot : Nat) (j : Fin 128) :
    (if j.val=slot then inf32 else routeWord candidate slot j)=routeWord candidate (slot+1) j := by
  by_cases chosen : j.val=slot
  · simp only [chosen,if_true,routeWord]
    rw [if_pos (Nat.lt_succ_self slot)]
  · have same : j.val<slot ↔ j.val<slot+1 := by omega
    simp only [if_neg chosen,routeWord,same]

end
end VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
