import bench.support.FP.Lemmas.StableTopK.ScratchBase
namespace VeriTile.Triton.FP.StableTopKScratch
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 6500000
set_option linter.unusedSimpArgs false

abbrev Clean α := Fin 1048576 → α
abbrev RankTile α := Values α .int [1048576,4096]

def cleanCell {α : Type} (values : Clean α) (row col : Nat) : α :=
  values ⟨readIndex 4096 256 row col,address_bound row col⟩

def rankRows {α : Type} (values : Clean α) : Values α .bf16 [1048576,4096] :=
  fun i=>cleanCell values i.1.val i.2.1.val

def advanceRank {α : Type} (eq lt : α→α→Bool) (values : Clean α)
    (other : Nat) (rank : RankTile α) : RankTile α :=
  fun i=>
    let a := cleanCell values i.1.val other
    let b := cleanCell values i.1.val i.2.1.val
    let aNaN := !(eq a a)
    let bNaN := !(eq b b)
    let strict := (aNaN && !bNaN) || ((!aNaN && !bNaN) && lt b a)
    let tied := (aNaN && bNaN) || eq a b
    rank i + (if strict || (tied && decide (other < i.2.1.val)) then 1 else 0)

def computeRank {α : Type} (eq lt : α→α→Bool) (values : Clean α) (stop : Nat) : RankTile α :=
  (List.range stop).foldl (fun rank step=>advanceRank eq lt values step rank) (fun _=>0)

theorem rank_succ {α : Type} (eq lt : α→α→Bool) (values : Clean α) (step : Nat) :
    computeRank eq lt values (step+1)=advanceRank eq lt values step (computeRank eq lt values step) := by
  simp [computeRank,List.range_succ,List.foldl_append]

structure RankNames where
  z : RegName
  lane : RegName
  row : RegName
  rank : RegName
  other : RegName

def valueRanks : RankNames := ⟨"r3_z","r3_lane","r3_row_values","r3_rank","r3_other"⟩
def indexRanks : RankNames := ⟨"r4_z","r4_lane","r4_row_values","r4_rank","r4_other"⟩

structure RankReady {α : Type} [Inhabited α] (names : RankNames) (d : Scratch) (s : State α)
    (values : Clean α) (ranks : RankTile α) : Prop where
  data : ∀ i : Fin 1048576, (s.mem d.clean i.val).read .bf16=values i
  z : s.regs .nat [1048576] names.z=some (fun i=>i.1.val)
  lane : s.regs .nat [4096] names.lane=some (fun i=>i.1.val)
  row : s.regs .bf16 [1048576,4096] names.row=some (rankRows values)
  rank : s.regs .int [1048576,4096] names.rank=some ranks

theorem loop_verified {α : Type} [Inhabited α] (rest : Algebra α) (eq lt : α→α→Bool)
    (bounds : RegionName→Nat) (d : Scratch) (names : RankNames) (code : List ComputeStmt)
    (values : Clean α) (limit : Nat)
    (next : ∀ cur s, cur<limit → RankReady names d s values (computeRank eq lt values cur) →
      ∃ t, run (model rest eq lt) code (s.setReg names.other .nat [] (fun _=>cur))=some t ∧
        Safety.traceSafeList (model rest eq lt) bounds code (s.setReg names.other .nat [] (fun _=>cur)) ∧
        RankReady names d t values (computeRank eq lt values (cur+1)) ∧ t.mem=s.mem)
    (cur : Nat) (inside : cur≤limit) (s : State α)
    (ready : RankReady names d s values (computeRank eq lt values cur)) :
    ∃ t, range (model rest eq lt) names.other cur limit 1 code s=some t ∧
      Safety.rangeSafe (model rest eq lt) bounds names.other cur limit 1 code s ∧
      RankReady names d t values (computeRank eq lt values limit) ∧ t.mem=s.mem := by
  by_cases h : cur<limit
  · obtain ⟨middle,stepRun,stepSafe,stepReady,frame⟩ := next cur s h ready
    obtain ⟨final,tailRun,tailSafe,tailReady,tailMem⟩ := loop_verified rest eq lt bounds d names code
      values limit next (cur+1) (by omega) middle stepReady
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

#axiomsClean rank_succ
#axiomsClean loop_verified
end
end VeriTile.Triton.FP.StableTopKScratch
