import VeriTile.Triton.Core.DiscreteReduction
import VeriTile.Meta.StatementAudit
import Mathlib.Data.Finset.Card
import Mathlib.Tactic

namespace VeriTile.Triton.FP.MTPBoundary
open VeriTile Triton
open scoped BigOperators
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 4000000

abbrev Lane := Fin 127

def marker (flags : Lane → Bool) (i : Lane) : Nat :=
  if flags i then i.val+1 else 129

def key (flags : Lane → Bool) (i : Lane) : Nat :=
  marker flags i *128+i.val

theorem key_lt (flags : Lane → Bool) (i j : Lane) :
    key flags i < key flags j ↔
      marker flags i < marker flags j ∨ (marker flags i=marker flags j ∧ i.val<j.val) := by
  unfold key
  have h1:=i.isLt
  have h2:=j.isLt
  omega

theorem key_injective (flags : Lane → Bool) : Function.Injective (key flags) := by
  intro i j same
  have h1 := i.isLt
  have h2 := j.isLt
  unfold key at same
  apply Fin.ext
  omega

def prior (flags : Lane → Bool) (i : Lane) : Finset Lane :=
  Finset.univ.filter (fun j=>key flags j < key flags i)

theorem mem_prior (flags : Lane → Bool) (i j : Lane) :
    j∈prior flags i ↔ key flags j < key flags i := by simp [prior]

def rank (flags : Lane → Bool) (i : Lane) : Nat := (prior flags i).card

theorem rank_increases (flags : Lane → Bool) {i j : Lane} (lt : key flags i < key flags j) :
    rank flags i < rank flags j := by
  apply Finset.card_lt_card
  refine Finset.ssubset_iff_subset_ne.mpr ⟨?_,?_⟩
  · intro u hu
    exact (mem_prior flags j u).mpr ((mem_prior flags i u).mp hu |>.trans lt)
  · intro same
    have iIn := (mem_prior flags j i).mpr lt
    rw [←same] at iIn
    exact (Nat.lt_irrefl _) ((mem_prior flags i i).mp iIn)

theorem rank_injective (flags : Lane → Bool) : Function.Injective (rank flags) := by
  intro i j same
  rcases lt_trichotomy (key flags i) (key flags j) with lt | eq | gt
  · have h:=rank_increases flags lt
    omega
  · exact key_injective flags eq
  · have h:=rank_increases flags gt
    omega

def countFlags (flags : Lane→Bool) : Nat :=
  ∑ i, if flags i then (1 : Nat) else 0

theorem two_flags (flags : Lane→Bool) (count : countFlags flags=2) :
    ∃ a b : Lane, a.val<b.val ∧ ∀ i, flags i=Bool.true ↔ i=a ∨ i=b := by
  classical
  let active := Finset.univ.filter fun i=>flags i=Bool.true
  have hc : active.card = 2 := by
    rw [show active.card=countFlags flags by
      unfold active countFlags
      rw [Finset.card_eq_sum_ones,Finset.sum_filter]]
    exact count
  obtain ⟨u,v,ne,setEq⟩ := Finset.card_eq_two.mp hc
  have hu (i : Lane) : flags i=Bool.true ↔ i=u ∨ i=v := by
    have hx : i∈active ↔ flags i=Bool.true := by simp [active]
    rw [←hx,setEq]
    simp
  rcases lt_or_gt_of_ne (fun eq : u.val=v.val => ne (Fin.ext eq)) with h|h
  · exact ⟨u,v,h,hu⟩
  · exact ⟨v,u,h,fun i=>(hu i).trans or_comm⟩

theorem first_two_ranks (flags : Lane→Bool) (a b : Lane) (ab : a.val<b.val)
    (which : ∀ i : Lane, flags i=Bool.true ↔ i=a ∨ i=b) :
    rank flags a=0 ∧ rank flags b=1 := by
  have ha := (which a).mpr (Or.inl rfl)
  have hb := (which b).mpr (Or.inr rfl)
  have main (i j : Lane) (hj : flags j=Bool.true) :
      key flags i < key flags j ↔ flags i=Bool.true ∧ i.val<j.val := by
    rw [key_lt]
    have hv := i.isLt
    have hw := j.isLt
    cases hi : flags i
    · simp [marker,hi,hj] <;> omega
    · simp [marker,hi,hj] <;> omega
  have aSet : prior flags a=∅ := by
    ext i
    rw [mem_prior,main i a ha,which i]
    simp only [Finset.notMem_empty,iff_false]
    rintro ⟨rfl | rfl,lt⟩
    all_goals omega
  have bSet : prior flags b={a} := by
    ext i
    rw [mem_prior,main i b hb,which i,Finset.mem_singleton]
    constructor
    · rintro ⟨rfl | rfl,lt⟩
      · rfl
      · omega
    · rintro rfl
      exact ⟨Or.inl rfl,ab⟩
  simp [rank,aSet,bSet]

def cutAt (flags : Lane→Bool) (output : Lane) (cutoff : Nat) : Nat :=
  TileShape.boolCount32 (fun j : Lane=>decide (rank flags j=output.val ∧ cutoff<j.val))

theorem cut_none (flags : Lane→Bool) (output : Lane)
    (noMatch : ∀ j, rank flags j ≠ output.val) (cutoff : Nat) :
    cutAt flags output cutoff=0 := by
  simp [cutAt,TileShape.boolCount32,noMatch]

theorem cut_one (flags : Lane→Bool) (output lane : Lane)
    (chosen : rank flags lane=output.val) (cutoff : Nat) :
    cutAt flags output cutoff=if cutoff<lane.val then 1 else 0 := by
  classical
  unfold cutAt TileShape.boolCount32
  have summand (j : Lane) : (if decide (rank flags j=output.val ∧ cutoff<j.val) then (1 : Nat) else 0) =
      if j=lane then (if cutoff<lane.val then 1 else 0) else 0 := by
    by_cases same : j=lane
    · subst j
      simp [chosen]
    · have other : rank flags j≠output.val := fun equal=>same (rank_injective flags (equal.trans chosen.symm))
      simp [same,other]
  rw [Finset.sum_congr rfl (fun j _=>summand j)]
  by_cases h : cutoff<lane.val <;> simp [h]

def index (flags : Lane→Bool) (output : Lane) : Nat := ∑ c : Lane, cutAt flags output c.val

theorem index_none (flags : Lane→Bool) (output : Lane) (noMatch : ∀ j, rank flags j ≠ output.val) :
    index flags output=0 := by simp [index,cut_none flags output noMatch]

theorem prefix_card (lane : Lane) : (Finset.univ.filter fun c : Lane=>c.val<lane.val).card=lane.val := by
  let below : Fin lane.val → Lane := fun i=>⟨i.val,i.isLt.trans lane.isLt⟩
  have inj : Function.Injective below := fun _ _ eq=>Fin.ext (congrArg (fun x : Lane=>x.val) eq)
  let mapping : Fin lane.val ↪ Lane := ⟨below,inj⟩
  have same : Finset.univ.map mapping=Finset.univ.filter fun c : Lane=>c.val<lane.val := by
    ext c
    simp only [Finset.mem_map,Finset.mem_univ,true_and,Finset.mem_filter]
    constructor
    · rintro ⟨i,rfl⟩
      exact i.isLt
    · intro hc
      exact ⟨⟨c.val,hc⟩,Fin.ext rfl⟩
  rw [←same]
  simp

theorem index_one (flags : Lane→Bool) (output lane : Lane)
    (chosen : rank flags lane=output.val) : index flags output=lane.val := by
  calc
    index flags output = ∑ c : Lane, (if c.val<lane.val then (1 : Nat) else 0) := by
      unfold index
      refine Finset.sum_congr rfl ?_
      intro c _
      exact cut_one flags output lane chosen c.val
    _ = (Finset.univ.filter (fun c : Lane => c.val<lane.val)).card :=
      (Finset.card_filter (fun c : Lane => c.val<lane.val) Finset.univ).symm
    _ = lane.val := prefix_card lane

theorem index_bound (flags : Lane→Bool) (output : Lane) : index flags output<127 := by
  by_cases h : ∃ lane, rank flags lane=output.val
  · obtain ⟨lane,chosen⟩ := h
    rw [index_one flags output lane chosen]
    exact lane.isLt
  · rw [index_none flags output (fun lane eq=>h ⟨lane,eq⟩)]
    decide

#axiomsClean two_flags
#axiomsClean first_two_ranks
#axiomsClean index_bound
end
end VeriTile.Triton.FP.MTPBoundary
