import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtCandidateValues
import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtOriginalRead
import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtOriginalSafety
import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtHead
import bench.support.FP.KernelReplay

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 18000
set_option maxHeartbeats 14000000
set_option linter.unusedSimpArgs false

def onlineWord : Cell Ext := Cell.mk .bf16 (Ext.fin (173/1024))

theorem candidate_outer (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hq : 131072≤bounds "q") (hk : 131072≤bounds "k") (hv : 131072≤bounds "v") (hy : 131072≤bounds "out")
    (head : Nat) (limit : head≤16) (s : State Ext) (setup : ready rest s)
    (sample : SampleMemory s.mem) (observed : 0<head → s.mem "out" observedOffset=onlineWord) :
    ∃ t, range (profile rest) "head" head 16 1 (candidateHead 16 64 128) s=some t ∧
      Safety.rangeSafe (profile rest) bounds "head" head 16 1 (candidateHead 16 64 128) s ∧
      t.mem "out" observedOffset=onlineWord := by
  by_cases active : head<16
  · let inv := fun b (state : State Ext) acc => SampleMemory state.mem ∧ Selected b acc
    have first : inv 0 (initialStage rest head s setup).val (initialAccumulator rest) := by
      refine ⟨?_,initial_selected rest⟩
      change SampleMemory (initialStage rest head s setup).val.mem
      rw [head_init_memory]
      exact sample
    have next (b : Nat) (inside : b<4) (state : State Ext) (acc : Accumulator)
        (given : BlockRegisters rest head acc state) (old : inv b state acc) :
        inv (b+1) (blockStage rest head b acc state given).val (nextAccumulator rest head b acc state given) := by
      refine ⟨?_,selected_step rest head b inside acc state given old.1 old.2⟩
      change SampleMemory (blockStage rest head b acc state given).val.mem
      rw [block_memory]
      exact old.1
    obtain ⟨t,finalInput,finalAcc,ran,safe,readyAfter,_,invAfter,output,exterior⟩ :=
      run_head rest head active bounds hq hk hv hy s setup inv first next
    have sampleAfter : SampleMemory t.mem := by
      constructor
      · intro i; rw [exterior "q" i (Or.inl (by decide))]; exact sample.q i
      · intro i; rw [exterior "k" i (Or.inl (by decide))]; exact sample.k i
      · intro i; rw [exterior "v" i (Or.inl (by decide))]; exact sample.v i
    have recorded : t.mem "out" observedOffset=onlineWord := by
      by_cases initialHead : head=0
      · subst head
        have word := output focus
        change t.mem "out" observedOffset=Cell.mk .bf16 (selectedValue rest finalAcc focus) at word
        refine word.trans (congrArg (Cell.mk .bf16) ?_)
        change (profile rest).cast none .real .bf16 ((profile rest).binary p32 .real .div
          (finalAcc.numerator (selectedRow,0,PUnit.unit)) (finalAcc.sum (selectedRow,0,PUnit.unit)))=_
        rw [invAfter.2.value,invAfter.2.normalizer]
        simp only [show (4:Nat)≠0 by decide,if_false]
        exact online_write
      · exact (exterior "out" observedOffset (Or.inr (separate_heads head (by omega) active))).trans
          (observed (by omega))
    obtain ⟨last,executed,safeTail,word⟩ := candidate_outer rest bounds hq hk hv hy (head+1) (by omega)
      t readyAfter sampleAfter (fun _=>recorded)
    refine ⟨last,?_,?_,word⟩
    · rw [range.eq_1]
      simpa only [Nat.one_ne_zero,if_false,active,if_true,bind,Option.bind,ran] using executed
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,active,if_true,ran]
      exact ⟨safe,safeTail⟩
  · have final : head=16 := by omega
    subst head
    refine ⟨s,?_,?_,observed (by decide)⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 16-head
decreasing_by omega

theorem run_candidate (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hq : 131072≤bounds "q") (hk : 131072≤bounds "k") (hv : 131072≤bounds "v") (hy : 131072≤bounds "out")
    (s : State Ext) (sample : SampleMemory s.mem) :
    ∃ t, run (profile rest) (candidateSource 16 64 128).surfaceBody s=some t ∧
      Safety.traceSafeList (profile rest) bounds (candidateSource 16 64 128).surfaceBody s ∧
      t.mem "out" observedOffset=onlineWord := by
  inline_lets =>
    let first := OnExt.setupExecution (profile rest) (dot16 rest) (dot16_available rest) 64 128 s
    have inputs : SampleMemory first.val.mem := by rw [setup_mem]; exact sample
    have readyFirst := OnExt.setup_ready (profile rest) (dot16 rest) (dot16_available rest) 64 128 s
    obtain ⟨t,executed,safe,value⟩ := candidate_outer rest bounds hq hk hv hy 0 (by decide)
      first.val readyFirst inputs (fun impossible=>False.elim (Nat.lt_irrefl _ impossible))
    refine ⟨t,?_,?_,value⟩
    · rw [candidate_stages,run_append]
      simp only [first.property,Option.bind_some,run,step,evalOp_unfold,bind,Option.bind,executed]
    · rw [candidate_stages,Safety.traceSafeList_append]
      refine ⟨setup_safe rest bounds s,?_⟩
      intro s' actual
      have same : s'=first.val := Option.some.inj (actual.symm.trans first.property)
      subst s'
      rw [Safety.traceSafeList_cons]
      refine ⟨?_,?_⟩
      · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
      · intro _ _
        simp [Safety.traceSafeList]

#axiomsClean run_candidate
end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
