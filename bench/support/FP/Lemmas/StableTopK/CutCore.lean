import bench.support.FP.Lemmas.StableTopK.RankCore
namespace VeriTile.Triton.FP.StableTopKScratch
open VeriTile Triton FP.Structural
noncomputable section
set_option maxHeartbeats 4500000

abbrev Picked α := Values α .bool [1048576,4096]
abbrev IndexTile α := Values α .int [1048576]

def selectedRanks {α : Type} (ranks : RankTile α) : Picked α :=
  fun i=>decide (ranks i = Int.ofNat (i.1.val%4096))

def advanceCut {α : Type} (chosen : Picked α) (cutoff : Nat) (acc : IndexTile α) : IndexTile α :=
  fun i=>acc i + Int.ofNat (TileShape.discreteBoolSum (shape:=[1048576,4096]) 1 Bool.false
    (fun j=>chosen j && decide (cutoff < j.2.1.val)) i)

def computeCut {α : Type} (chosen : Picked α) (stop : Nat) : IndexTile α :=
  (List.range stop).foldl (fun acc cutoff=>advanceCut chosen cutoff acc) (fun _=>0)

theorem cut_succ {α : Type} (chosen : Picked α) (cutoff : Nat) :
    computeCut chosen (cutoff+1)=advanceCut chosen cutoff (computeCut chosen cutoff) := by
  simp [computeCut,List.range_succ,List.foldl_append]

structure CutNames where
  selected : RegName
  count : RegName
  cutoff : RegName

def valueCuts : CutNames := ⟨"r3_selected","r3_value","r3_cutoff"⟩
def indexCuts : CutNames := ⟨"r4_selected","r4_value","r4_cutoff"⟩

structure CutReady {α : Type} (rankNames : RankNames) (names : CutNames) (s : State α)
    (chosen : Picked α) (acc : IndexTile α) : Prop where
  z : s.regs .nat [1048576] rankNames.z=some (fun i=>i.1.val)
  lane : s.regs .nat [4096] rankNames.lane=some (fun i=>i.1.val)
  selected : s.regs .bool [1048576,4096] names.selected=some chosen
  count : s.regs .int [1048576] names.count=some acc

theorem cut_loop {α : Type} [Inhabited α] (M : Algebra α) (bounds : RegionName→Nat)
    (rankNames : RankNames) (names : CutNames) (code : List ComputeStmt) (chosen : Picked α)
    (limit : Nat)
    (next : ∀ cur s, cur<limit → CutReady rankNames names s chosen (computeCut chosen cur) →
      ∃ t, run M code (s.setReg names.cutoff .nat [] (fun _=>cur))=some t ∧
        Safety.traceSafeList M bounds code (s.setReg names.cutoff .nat [] (fun _=>cur)) ∧
        CutReady rankNames names t chosen (computeCut chosen (cur+1)) ∧ t.mem=s.mem)
    (cur : Nat) (inside : cur≤limit) (s : State α)
    (ready : CutReady rankNames names s chosen (computeCut chosen cur)) :
    ∃ t, range M names.cutoff cur limit 1 code s=some t ∧
      Safety.rangeSafe M bounds names.cutoff cur limit 1 code s ∧
      CutReady rankNames names t chosen (computeCut chosen limit) ∧ t.mem=s.mem := by
  by_cases h : cur<limit
  · obtain ⟨middle,stepRun,stepSafe,stepReady,frame⟩ := next cur s h ready
    obtain ⟨final,tailRun,tailSafe,tailReady,tailMem⟩ := cut_loop M bounds rankNames names code chosen
      limit next (cur+1) (by omega) middle stepReady
    refine ⟨final,?_,?_,tailReady,tailMem.trans frame⟩
    · rw [range.eq_1]
      simp [h,stepRun,tailRun]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,h,if_true,stepRun]
      exact ⟨stepSafe,tailSafe⟩
  · have same : cur=limit := by omega
    subst cur
    refine ⟨s,?_,?_,ready,rfl⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by limit-cur
decreasing_by omega

#axiomsClean cut_succ
#axiomsClean cut_loop
end
end VeriTile.Triton.FP.StableTopKScratch
