import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtOriginalRead
import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtOriginalSafety
import bench.support.FP.KernelReplay

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 10000000
set_option linter.unusedSimpArgs false

theorem original_outer (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hq : 131072≤bounds "q") (hk : 131072≤bounds "k") (hv : 131072≤bounds "v") (hy : 131072≤bounds "out")
    (head : Nat) (limit : head≤16) (s : State Ext)
    (setup : Ready (profile rest) (dot16 rest) (dot16_available rest) 64 128 s)
    (sample : SampleMemory s.mem)
    (observed : 0<head → s.mem "out" observedOffset=materializedCell) :
    ∃ t, range (profile rest) "head" head 16 1 (body Bool.false 16 64 128) s=some t ∧
      Safety.rangeSafe (profile rest) bounds "head" head 16 1 (body Bool.false 16 64 128) s ∧
      t.mem "out" observedOffset=materializedCell := by
  by_cases active : head<16
  · obtain ⟨next,ran,available,wordAt,frame⟩ :=
      original_body_summary (profile rest) (dot16 rest) (dot16_available rest) 16 64 128 head
        (by decide) (by decide) (by decide) s setup
    have nextSample : SampleMemory next.mem := by
      constructor
      · intro i; rw [frame "q" i (Or.inl (by decide))]; exact sample.q i
      · intro i; rw [frame "k" i (Or.inl (by decide))]; exact sample.k i
      · intro i; rw [frame "v" i (Or.inl (by decide))]; exact sample.v i
    have keep : next.mem "out" observedOffset=materializedCell := by
      by_cases first : head=0
      · subst head
        have observedWord := wordAt focus
        change next.mem "out" observedOffset=_
        exact observedWord.trans (congrArg (Cell.mk .bf16) (original_value rest s.mem sample 0 0))
      · exact (frame "out" observedOffset (Or.inr (separate_heads head (by omega) active))).trans
          (observed (by omega))
    obtain ⟨t,runTail,safeTail,value⟩ := original_outer rest bounds hq hk hv hy (head+1) (by omega)
      next available nextSample (fun _=>keep)
    refine ⟨t,?_,?_,value⟩
    · rw [range.eq_1]
      simpa only [Nat.one_ne_zero,if_false,active,if_true,bind,Option.bind,ran] using runTail
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,active,if_true,ran]
      exact ⟨original_head_safe (profile rest) (dot16 rest) (dot16_available rest) head active bounds hq hk hv hy s setup,safeTail⟩
  · have endAt : head=16 := by omega
    subst head
    refine ⟨s,?_,?_,observed (by decide)⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 16-head
decreasing_by omega

theorem run_original (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hq : 131072≤bounds "q") (hk : 131072≤bounds "k") (hv : 131072≤bounds "v") (hy : 131072≤bounds "out")
    (s : State Ext) (sample : SampleMemory s.mem) :
    ∃ t, run (profile rest) (originalSource 16 64 128).surfaceBody s=some t ∧
      Safety.traceSafeList (profile rest) bounds (originalSource 16 64 128).surfaceBody s ∧
      t.mem "out" observedOffset=materializedCell := by
  inline_lets =>
    let first := setupExecution (profile rest) (dot16 rest) (dot16_available rest) 64 128 s
    have inputs : SampleMemory first.val.mem := by rw [setup_mem]; exact sample
    have readyFirst := setup_ready (profile rest) (dot16 rest) (dot16_available rest) 64 128 s
    obtain ⟨t,executed,safe,value⟩ := original_outer rest bounds hq hk hv hy 0 (by decide)
      first.val readyFirst inputs (fun impossible=>False.elim (Nat.lt_irrefl _ impossible))
    change ∃ t, run (profile rest) (source Bool.false 16 64 128).surfaceBody s=some t ∧
        Safety.traceSafeList (profile rest) bounds (source Bool.false 16 64 128).surfaceBody s ∧
        t.mem "out" observedOffset=materializedCell
    refine ⟨t,?_,?_,value⟩
    · rw [source_code,run_append]
      simp only [first.property,Option.bind_some,run,step,evalOp_unfold,bind,Option.bind,executed]
    · rw [source_code,Safety.traceSafeList_append]
      refine ⟨setup_safe rest bounds s,?_⟩
      intro s' actual
      have same : s'=first.val := Option.some.inj (actual.symm.trans first.property)
      subst s'
      rw [Safety.traceSafeList_cons]
      refine ⟨?_,?_⟩
      · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
      · intro _ _
        simp [Safety.traceSafeList]

#axiomsClean run_original
end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
