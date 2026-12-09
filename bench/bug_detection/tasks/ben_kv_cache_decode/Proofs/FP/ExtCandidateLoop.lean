import bench.bug_detection.tasks.ben_kv_cache_decode.Proofs.FP.ExtCandidateMemory
import bench.support.FP.Lemmas.StableTopK.Trace
import bench.support.FP.Lemmas.BaddbmmMask.ScheduleBinding
import bench.support.FP.KernelReplay
namespace VeriTile.Triton.FP.KVCacheDecode.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.StableTopKScratch (Trace)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt (DotOracle DotSupport)
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 18000000

def candidateRows (depth : Nat) (rows : List Nat) :=
  rows.flatMap (fun row=>candidateRow (row+1) (row+2) depth)

theorem rows_execute (M : Algebra Ext) (dot : DotOracle) (supp : DotSupport M dot)
    (depth head : Nat) (width : depth≤128) (group : head<16) (b : RegionName→Nat)
    (hq : 65536≤b "q") (hk : 65536≤b "k") (hv : 65536≤b "v") (ho : 65536≤b "out")
    (rows : List Nat) (within : ∀ row∈rows, row<31) (s : State Ext)
    (ready : CandidateReady M depth s)
    (current : s.regs .nat [] "head"=some (fun _=>head)) :
    ∃ t, Trace M b (candidateRows depth rows) s t ∧ CandidateReady M depth t ∧
      t.regs .nat [] "head"=some (fun _=>head) ∧ t.mem "out" 0=s.mem "out" 0 := by
  inline_lets =>
    induction rows generalizing s with
    | nil =>
      exact ⟨s,⟨by simp [candidateRows,run],by simp [candidateRows]⟩,ready,current,rfl⟩
    | cons i rows ih =>
      have slot : i<31 := within i (by simp)
      have rest (j : Nat) (mem : j∈rows) : j<31 := within j (by simp [mem])
      let ran := rowExecution M dot supp (i+1) (i+2) depth head (by omega) s ready current
      have safe := row_safe M dot supp (i+1) (i+2) depth head (by omega)
        width group (by omega) (by omega) s ready current b hq hk hv ho
      have tr : Trace M b (candidateRow (i+1) (i+2) depth) s ran.val := ⟨ran.property,safe⟩
      have active := row_ready M dot supp (i+1) (i+2) depth head (by omega) s ready current
      have aligned := row_current M dot supp (i+1) (i+2) depth head (by omega) s ready current
      have first : ran.val.mem "out" 0=s.mem "out" 0 := by
        apply row_frame M dot supp (i+1) (i+2) depth head (by omega) s ready current
        right
        intro j h
        unfold writeOffset at h
        omega
      obtain ⟨t,tail,readyT,currentT,frame⟩ := ih rest ran.val active aligned
      refine ⟨t,?_,readyT,currentT,frame.trans first⟩
      exact tr.concat tail

theorem candidate_head_exec (M : Algebra Ext) (dot : DotOracle) (supp : DotSupport M dot)
    (depth head : Nat) (depthPositive : 0<depth) (width : depth≤128) (group : head<16)
    (b : RegionName→Nat) (hq : 65536≤b "q") (hk : 65536≤b "k") (hv : 65536≤b "v") (ho : 65536≤b "out")
    (s : State Ext) (ready : CandidateReady M depth s) :
    ∃ t, Trace M b (candidateBody depth) (s.setReg "head" .nat [] (fun _=>head)) t ∧
      CandidateReady M depth t ∧
      (0<head → t.mem "out" 0=s.mem "out" 0) ∧
      (head=0 → t.mem "out" 0=Cell.mk .bf16 (decodeResult M dot s.mem 0 1 depth 0 (0,⟨0,depthPositive⟩,PUnit.unit))) := by
  inline_lets =>
    let active := s.setReg "head" .nat [] (fun _=>head)
    have init : CandidateReady M depth active := by
      constructor <;> simp [active,State.setReg,ready.h,ready.scale]
    have current : active.regs .nat [] "head"=some (fun _=>head) := by simp [active,State.setReg]
    let first := firstExecution M dot supp depth head active init current
    have firstTrace : Trace M b (candidateFirstRow depth) active first.val :=
      ⟨first.property,first_safe M dot supp depth head width group active init current b hq hk hv ho⟩
    have preserved := first_ready M dot supp depth head active init current
    have aligned := first_current M dot supp depth head active init current
    obtain ⟨t,tail,readyT,_,frame⟩ := rows_execute M dot supp depth head width group b hq hk hv ho
      (List.range 31) (fun _ h=>List.mem_range.mp h) first.val preserved aligned
    refine ⟨t,firstTrace.concat tail,readyT,?_,?_⟩
    · intro later
      refine frame.trans ?_
      have h := first_frame M dot supp depth head active init current "out" 0 (Or.inr ?_)
      · exact h
      · intro j h
        unfold writeOffset at h
        omega
    · intro eq
      subst head
      exact frame.trans (first_word M dot supp depth depthPositive active init current)

theorem candidate_tail (M : Algebra Ext) (dot : DotOracle) (supp : DotSupport M dot)
    (depth : Nat) (positive : 0<depth) (width : depth≤128)
    (b : RegionName→Nat) (hq : 65536≤b "q") (hk : 65536≤b "k") (hv : 65536≤b "v") (ho : 65536≤b "out")
    (head : Nat) (inside : head≤16) (after : 0<head) (s : State Ext) (ready : CandidateReady M depth s) :
    ∃ t, range M "head" head 16 1 (candidateBody depth) s=some t ∧
      Safety.rangeSafe M b "head" head 16 1 (candidateBody depth) s ∧ t.mem "out" 0=s.mem "out" 0 := by
  by_cases h : head<16
  · obtain ⟨next,step,ok,frame,_⟩ := candidate_head_exec M dot supp depth head positive width h b hq hk hv ho s ready
    obtain ⟨t,tail,safe,frameT⟩ :=
      candidate_tail M dot supp depth positive width b hq hk hv ho (head+1) (by omega) (by omega) next ok
    refine ⟨t,?_,?_,frameT.trans (frame after)⟩
    · rw [range.eq_1]
      simp [h,step.ran,tail]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,h,if_true,step.ran]
      exact ⟨step.safe,safe⟩
  · have last : head=16 := by omega
    subst head
    refine ⟨s,?_,?_,rfl⟩
    · rw [range.eq_1]; simp
    · rw [Safety.rangeSafe.eq_1]; simp
termination_by 16-head
decreasing_by omega

theorem candidate_trace (M : Algebra Ext) (dot : DotOracle) (supp : DotSupport M dot)
    (depth : Nat) (positive : 0<depth) (width : depth≤128) (b : RegionName→Nat)
    (hq : 65536≤b "q") (hk : 65536≤b "k") (hv : 65536≤b "v") (ho : 65536≤b "out")
    (s : State Ext) :
    ∃ t, Trace M b (candidateHead depth ++
      [.forRangeDyn "head" (.constNat 0) (.constNat 16) (.constNat 1) (candidateBody depth)]) s t ∧
      t.mem "out" 0=Cell.mk .bf16 (decodeResult M dot s.mem 0 1 depth 0 (0,⟨0,positive⟩,PUnit.unit)) := by
  inline_lets =>
    let prologue := candidateSetup M depth s
    have trace : Trace M b (candidateHead depth) s prologue.val :=
      ⟨prologue.property,candidate_setup_safe M depth b s⟩
    have ready := candidate_setup_ready M depth s
    obtain ⟨next,first,active,_,read⟩ :=
      candidate_head_exec M dot supp depth 0 positive width (by decide) b hq hk hv ho prologue.val ready
    obtain ⟨t,done,safe,frame⟩ :=
      candidate_tail M dot supp depth positive width b hq hk hv ho 1 (by decide) (by decide) next active
    have runs : range M "head" 0 16 1 (candidateBody depth) prologue.val=some t := by
      rw [range.eq_1]
      simp [first.ran,done]
    have guarded : Safety.rangeSafe M b "head" 0 16 1 (candidateBody depth) prologue.val := by
      rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,show 0<16 by decide,if_true,first.ran,Nat.zero_add]
      exact ⟨first.safe,safe⟩
    refine ⟨t,trace.concat (Trace.rangeStmt runs guarded),frame.trans ?_⟩
    exact read rfl

#axiomsClean rows_execute
#axiomsClean candidate_head_exec
#axiomsClean candidate_tail
#axiomsClean candidate_trace
end
end VeriTile.Triton.FP.KVCacheDecode.OnExt
