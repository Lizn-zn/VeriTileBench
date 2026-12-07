import bench.bug_detection.tasks.attn_qknorm_wrong_dim.Proofs.FP.ExtSafety
import bench.support.FP.Lemmas.QKNormDimension.ExtAttentionValues
import bench.bug_detection.tasks.attn_qknorm_wrong_dim.Proofs.FP.ExtNormValues
import bench.support.FP.KernelReplay

namespace VeriTile.Triton.FP.QKNormDimension.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding nan16
noncomputable section
set_option maxRecDepth 22000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false

/-- What each kernel leaves in output row 1, lane 0 of head 0 (cell 2048). -/
def Observed (candidate : Bool) (cell : Cell Ext) : Prop :=
  if candidate then cell = Cell.mk .bf16 (Ext.fin 0)
  else ∃ z, cell = Cell.mk .bf16 (Ext.fin z) ∧ (2 : ℝ) ^ (-35 : ℤ) ≤ z

private theorem append_run (rest : Algebra Ext) (a b : List ComputeStmt) (x y z : State Ext)
    (first : run (profile rest) a x=some y) (last : run (profile rest) b y=some z) :
    run (profile rest) (a++b) x=some z := by
  rw [run_append,first]
  exact last

private theorem append_safe (rest : Algebra Ext) (bounds : RegionName → Nat) (a b : List ComputeStmt)
    (x y : State Ext) (first : run (profile rest) a x=some y)
    (aSafe : Safety.traceSafeList (profile rest) bounds a x) (bSafe : Safety.traceSafeList (profile rest) bounds b y) :
    Safety.traceSafeList (profile rest) bounds (a++b) x := by
  rw [Safety.traceSafeList_append]
  refine ⟨aSafe,?_⟩
  intro t actual
  have eq := Option.some.inj (actual.symm.trans first)
  subst t
  exact bSafe

structure Bounds (extent : RegionName → Nat) : Prop where
  q : 32768≤extent "q"
  k : 32768≤extent "k"
  v : 32768≤extent "v"
  qw : 128≤extent "qw"
  kw : 128≤extent "kw"
  out : 32768≤extent "out"

theorem head_stage (rest : Algebra Ext) (candidate : Bool)
    (bounds : RegionName → Nat) (memoryBounds : Bounds bounds)
    (head : Nat) (inside : head<16) (s : State Ext) (ready : Ready rest s) (sample : SampleMemory s.mem)
    (earlier : 0<head → Observed candidate (s.mem "out" 2048)) :
    ∃ t, run (profile rest) (headBody candidate 16 16 128) (s.setReg "head" .nat [] (fun _=>head))=some t ∧
      Safety.traceSafeList (profile rest) bounds (headBody candidate 16 16 128) (s.setReg "head" .nat [] (fun _=>head)) ∧
      Ready rest t ∧ SampleMemory t.mem ∧ Observed candidate (t.mem "out" 2048) := by
  inline_lets =>
    let q := queryStage rest candidate head s ready
    have qReady := query_registers rest candidate head s ready
    let k := keyStage rest candidate head q.val qReady
    have kReady := key_registers rest candidate head q.val qReady
    let last := attentionStage rest candidate head k.val kReady
    have carried : k.val.mem=s.mem := (key_memory rest candidate head q.val qReady).trans
      (query_memory rest candidate head s ready)
    have sampleAfter : SampleMemory last.val.mem := by
      constructor
      · intro i; rw [attention_frame rest candidate head k.val kReady "q" i (Or.inl (by decide)),carried]; exact sample.query i
      · intro i; rw [attention_frame rest candidate head k.val kReady "k" i (Or.inl (by decide)),carried]; exact sample.key i
      · intro i; rw [attention_frame rest candidate head k.val kReady "v" i (Or.inl (by decide)),carried]; exact sample.value i
      · intro i; rw [attention_frame rest candidate head k.val kReady "qw" i (Or.inl (by decide)),carried]; exact sample.queryWeight i
      · intro i; rw [attention_frame rest candidate head k.val kReady "kw" i (Or.inl (by decide)),carried]; exact sample.keyWeight i
    have observed : Observed candidate (last.val.mem "out" 2048) := by
      by_cases firstHead : head=0
      · subst head
        have saved : SampleMemory k.val.mem := by rw [carried]; exact sample
        have readback := attention_written rest candidate 0 k.val kReady (row1,lane0,PUnit.unit)
        change last.val.mem "out" 2048=_ at readback
        rw [readback]
        cases candidate
        · obtain ⟨z, hz, bound⟩ := original_output rest k.val.mem saved
          exact ⟨z, by rw [hz], bound⟩
        · show _ = _
          rw [candidate_output rest k.val.mem saved]
      · have positive : 0<head := by omega
        have frame : ∀ i : TileIndex [16,128], OnExt.headOffset 16 128 head i≠2048 := by
          intro i
          unfold OnExt.headOffset
          have := i.2.1.isLt
          omega
        rw [attention_frame rest candidate head k.val kReady "out" 2048 (Or.inr frame),
          congrFun (congrFun carried "out") 2048]
        exact earlier positive
    refine ⟨last.val,?_,?_,attention_ready rest candidate head k.val kReady,sampleAfter,observed⟩
    · rw [head_code]
      exact append_run _ _ _ _ _ _ q.property (append_run _ _ _ _ _ _ k.property last.property)
    · rw [head_code]
      refine append_safe _ _ _ _ _ _ q.property
        (query_safe rest candidate head inside bounds memoryBounds.q memoryBounds.qw s ready) ?_
      exact append_safe _ _ _ _ _ _ k.property
        (key_safe rest candidate head inside bounds memoryBounds.k memoryBounds.kw q.val qReady)
        (attention_safe rest candidate head inside bounds memoryBounds.v memoryBounds.out k.val kReady)

theorem heads_loop (rest : Algebra Ext) (candidate : Bool)
    (bounds : RegionName → Nat) (memoryBounds : Bounds bounds)
    (head : Nat) (limit : head≤16) (s : State Ext) (ready : Ready rest s) (sample : SampleMemory s.mem)
    (earlier : 0<head → Observed candidate (s.mem "out" 2048)) :
    ∃ t, range (profile rest) "head" head 16 1 (headBody candidate 16 16 128) s=some t ∧
      Safety.rangeSafe (profile rest) bounds "head" head 16 1 (headBody candidate 16 16 128) s ∧
      Observed candidate (t.mem "out" 2048) := by
  by_cases inside : head<16
  · obtain ⟨next,ran,safe,readyAfter,inputsAtNext,observed⟩ :=
      head_stage rest candidate bounds memoryBounds head inside s ready sample earlier
    obtain ⟨t,executed,safeTail,word⟩ := heads_loop rest candidate bounds memoryBounds (head+1)
      (by omega) next readyAfter inputsAtNext (fun _=>observed)
    refine ⟨t,?_,?_,word⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,ran,bind,Option.bind,executed]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,ran]
      exact ⟨safe,safeTail⟩
  · have same : head=16 := by omega
    subst head
    refine ⟨s,?_,?_,earlier (by decide)⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 16-head
decreasing_by omega

theorem run_source (rest : Algebra Ext) (candidate : Bool) (bounds : RegionName → Nat)
    (bounded : Bounds bounds) (s : State Ext) (sample : SampleMemory s.mem) :
    ∃ t, run (profile rest) (source candidate 16 16 128).surfaceBody s=some t ∧
      Safety.traceSafeList (profile rest) bounds (source candidate 16 16 128).surfaceBody s ∧
      Observed candidate (t.mem "out" 2048) := by
  inline_lets =>
    let start := OnExt.setupExecution (profile rest) (dot rest) (dot_supported rest) 16 128 s
    have ready := OnExt.setup_ready (profile rest) (dot rest) (dot_supported rest) 16 128 s
    have inputs : SampleMemory start.val.mem := sample
    obtain ⟨t,executed,safe,word⟩ := heads_loop rest candidate bounds bounded
      0 (by decide) start.val ready inputs (fun h=>False.elim (Nat.lt_irrefl _ h))
    refine ⟨t,?_,?_,word⟩
    · rw [source_code,run_append]
      simp only [start.property,Option.bind_some,run,step,evalOp_unfold,bind,Option.bind,executed]
    · rw [source_code]
      refine append_safe _ _ _ _ _ _ start.property (setup_safe rest bounds s) ?_
      rw [Safety.traceSafeList_cons]
      refine ⟨?_,?_⟩
      · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
      · intro _ _
        simp [Safety.traceSafeList]

#axiomsClean run_source
end
end VeriTile.Triton.FP.QKNormDimension.Rounded
