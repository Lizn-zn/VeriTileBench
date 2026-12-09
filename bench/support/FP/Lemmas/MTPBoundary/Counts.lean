import bench.support.FP.Lemmas.MTPBoundary.Ordering
namespace VeriTile.Triton.FP.MTPBoundary
open VeriTile Triton
open scoped BigOperators
noncomputable section
set_option maxRecDepth 11000
set_option maxHeartbeats 5000000

def laneMod (i : Nat) : Lane := ⟨i%127,Nat.mod_lt _ (by decide)⟩

theorem laneMod_val (i : Lane) : laneMod i.val=i := Fin.ext (Nat.mod_eq_of_lt i.isLt)

def rankPrefix (flags : Lane→Bool) (lane : Lane) (stop : Nat) : Nat :=
  ∑ i ∈ Finset.range stop, if key flags (laneMod i) < key flags lane then 1 else 0

theorem rankPrefix_succ (flags : Lane→Bool) (lane : Lane) (stop : Nat) :
    rankPrefix flags lane (stop+1)=rankPrefix flags lane stop +
      if key flags (laneMod stop) < key flags lane then 1 else 0 := by
  exact Finset.sum_range_succ _ _

theorem rankPrefix_full (flags : Lane→Bool) (lane : Lane) : rankPrefix flags lane 127=rank flags lane := by
  unfold rankPrefix rank prior
  trans ∑ i : Lane, if key flags (laneMod i.val) < key flags lane then (1 : Nat) else 0
  · exact (Fin.sum_univ_eq_sum_range _ 127).symm
  trans ∑ i : Lane, if key flags i < key flags lane then (1 : Nat) else 0
  · apply Finset.sum_congr rfl
    intro i _
    rw [laneMod_val i]
  · exact (Finset.card_filter _ _).symm

def indexPrefix (flags : Lane→Bool) (output : Lane) (stop : Nat) : Nat :=
  ∑ i ∈ Finset.range stop, cutAt flags output i

theorem indexPrefix_succ (flags : Lane→Bool) (output : Lane) (stop : Nat) :
    indexPrefix flags output (stop+1)=indexPrefix flags output stop+cutAt flags output stop :=
  Finset.sum_range_succ _ _

theorem indexPrefix_full (flags : Lane→Bool) (output : Lane) : indexPrefix flags output 127=index flags output :=
  (Fin.sum_univ_eq_sum_range _ 127).symm

def scanPrefix (flags : Lane→Bool) (lane : Lane) (stop : Nat) : Nat :=
  ∑ i ∈ Finset.range stop, if i≤lane.val ∧ flags (laneMod i)=Bool.true then 1 else 0

theorem scanPrefix_succ (flags : Lane→Bool) (lane : Lane) (stop : Nat) :
    scanPrefix flags lane (stop+1)=scanPrefix flags lane stop+
      if stop≤lane.val ∧ flags (laneMod stop)=Bool.true then 1 else 0 :=
  Finset.sum_range_succ _ _

theorem scanPrefix_full (flags : Lane→Bool) (output a b : Lane) (ne : a≠b)
    (which : ∀ i : Lane, flags i=Bool.true ↔ i=a ∨ i=b) :
    scanPrefix flags output 127 =
      (if a.val≤output.val then 1 else 0)+(if b.val≤output.val then 1 else 0) := by
  unfold scanPrefix
  trans ∑ i : Lane, if i.val≤output.val ∧ flags (laneMod i.val)=Bool.true then (1 : Nat) else 0
  · exact (Fin.sum_univ_eq_sum_range _ 127).symm
  trans ∑ i : Lane, ((if i=a then (if a.val≤output.val then (1 : Nat) else 0) else 0) +
                    (if i=b then (if b.val≤output.val then (1 : Nat) else 0) else 0))
  · apply Finset.sum_congr rfl
    intro i _
    simp only [laneMod_val,which]
    by_cases ha : i=a
    · subst i
      simp [ne]
    · by_cases hb : i=b
      · subst i
        simp [ha]
      · simp [ha,hb]
  · rw [Finset.sum_add_distrib,Finset.sum_ite_eq',Finset.sum_ite_eq']
    simp

def selectPosition (flags : Lane→Bool) (lane : Lane) (order : Nat) : Nat :=
  if flags lane=Bool.true ∧ scanPrefix flags lane 127=order then lane.val+1 else 0

theorem select_first (flags : Lane→Bool) (a b output : Lane) (ab : a.val<b.val)
    (which : ∀ i : Lane, flags i=Bool.true ↔ i=a ∨ i=b) :
    selectPosition flags output 1=if output=a then a.val+1 else 0 := by
  have ne : a≠b := fun h=>Nat.ne_of_lt ab (congrArg (fun x : Lane=>x.val) h)
  unfold selectPosition
  simp only [which,scanPrefix_full flags output a b ne which]
  by_cases ha : output=a
  · subst output
    simp [show ¬b.val≤a.val by omega]
  · by_cases hb : output=b
    · subst output
      simp [ha,show a.val≤b.val by omega]
    · simp [ha,hb]

theorem select_second (flags : Lane→Bool) (a b output : Lane) (ab : a.val<b.val)
    (which : ∀ i : Lane, flags i=Bool.true ↔ i=a ∨ i=b) :
    selectPosition flags output 2=if output=b then b.val+1 else 0 := by
  have ne : a≠b := fun h=>Nat.ne_of_lt ab (congrArg (fun x : Lane=>x.val) h)
  unfold selectPosition
  simp only [which,scanPrefix_full flags output a b ne which]
  by_cases hb : output=b
  · subst output
    simp [show a.val≤b.val by omega]
  · by_cases ha : output=a
    · subst output
      simp [hb,show ¬b.val≤a.val by omega]
    · simp [ha,hb]

def positionPrefix (flags : Lane→Bool) (order stop : Nat) : Nat :=
  ∑ i ∈ Finset.range stop, selectPosition flags (laneMod i) order

theorem positionPrefix_succ (flags : Lane→Bool) (order stop : Nat) :
    positionPrefix flags order (stop+1)=positionPrefix flags order stop+
      selectPosition flags (laneMod stop) order :=
  Finset.sum_range_succ _ _

theorem position_first (flags : Lane→Bool) (a b : Lane) (ab : a.val<b.val)
    (which : ∀ i : Lane, flags i=Bool.true ↔ i=a ∨ i=b) :
    positionPrefix flags 1 127=a.val+1 := by
  unfold positionPrefix
  trans ∑ i : Lane, selectPosition flags (laneMod i.val) 1
  · exact (Fin.sum_univ_eq_sum_range _ 127).symm
  trans ∑ i : Lane, if i=a then a.val+1 else 0
  · exact Finset.sum_congr rfl (fun i _=>by rw [laneMod_val,select_first flags a b i ab which])
  · simp

theorem position_second (flags : Lane→Bool) (a b : Lane) (ab : a.val<b.val)
    (which : ∀ i : Lane, flags i=Bool.true ↔ i=a ∨ i=b) :
    positionPrefix flags 2 127=b.val+1 := by
  unfold positionPrefix
  trans ∑ i : Lane, selectPosition flags (laneMod i.val) 2
  · exact (Fin.sum_univ_eq_sum_range _ 127).symm
  trans ∑ i : Lane, if i=b then b.val+1 else 0
  · exact Finset.sum_congr rfl (fun i _=>by rw [laneMod_val,select_second flags a b i ab which])
  · simp

#axiomsClean rankPrefix_full
#axiomsClean indexPrefix_full
#axiomsClean position_first
#axiomsClean position_second
end
end VeriTile.Triton.FP.MTPBoundary
