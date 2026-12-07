import bench.bug_detection.tasks.attn_fa_bf16_accum.Proofs.FP.ExtSafety
import bench.bug_detection.tasks.attn_fa_bf16_accum.Proofs.FP.ExtMemory
import bench.support.FP.KernelReplay

/-! Both kernels run on any backend that computes the two matrix products.
The original stores its product row by row; the candidate stores the bf16
accumulator obtained by folding the keys in order. -/
namespace VeriTile.Triton.FP.AttentionBF16Accum.Ported
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph
open VeriTile.Triton.FP.AttentionBF16Accum
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false

theorem seq_run (M : Algebra Ext) (front back : List ComputeStmt)
    (s t u : State Ext) (first : run M front s=some t) (second : run M back t=some u) :
    run M (front++back) s=some u := by
  rw [run_append,first]
  exact second

theorem seq_safe (M : Algebra Ext) (bounds : RegionName → Nat) (front back : List ComputeStmt)
    (s t : State Ext) (first : run M front s=some t)
    (frontSafe : Safety.traceSafeList M bounds front s) (backSafe : Safety.traceSafeList M bounds back t) :
    Safety.traceSafeList M bounds (front++back) s := by
  rw [Safety.traceSafeList_append]
  refine ⟨frontSafe,?_⟩
  intro t' ran
  have equal := Option.some.inj (ran.symm.trans first)
  subst t'
  exact backSafe

def naturalLoop (idx : RegName) (n : Nat) (code : List ComputeStmt) : ComputeStmt :=
  .forRangeDyn idx (.constNat 0) (.constNat n) (.constNat 1) code

theorem range_run (M : Algebra Ext) (idx : RegName) (n : Nat) (code : List ComputeStmt)
    (s t : State Ext) (executed : range M idx 0 n 1 code s=some t) :
    run M [naturalLoop idx n code] s=some t := by
  simp only [naturalLoop,run,step,evalOp_unfold,bind,Option.bind,executed]

theorem range_safe (M : Algebra Ext) (bounds : RegionName → Nat) (idx : RegName) (n : Nat)
    (code : List ComputeStmt) (s : State Ext) (safe : Safety.rangeSafe M bounds idx 0 n 1 code s) :
    Safety.traceSafeList M bounds [naturalLoop idx n code] s := by
  rw [Safety.traceSafeList_cons]
  refine ⟨?_,?_⟩
  · simpa [naturalLoop,Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
  · intro t _
    simp [Safety.traceSafeList]

theorem head_range_one (M : Algebra Ext) (bounds : RegionName → Nat) (code : List ComputeStmt)
    (s t : State Ext) (executed : run M code (s.setReg "head" .nat [] (fun _=>0))=some t)
    (safe : Safety.traceSafeList M bounds code (s.setReg "head" .nat [] (fun _=>0))) :
    run M [naturalLoop "head" 1 code] s=some t ∧
      Safety.traceSafeList M bounds [naturalLoop "head" 1 code] s := by
  constructor
  · apply range_run
    have endRun : range M "head" 1 1 1 code t=some t := by rw [range.eq_1]; simp
    rw [range.eq_1]
    simp only [Nat.one_ne_zero,if_false,Nat.zero_lt_one,if_true,executed,bind,Option.bind,Nat.zero_add,endRun]
  · apply range_safe
    have endSafe : Safety.rangeSafe M bounds "head" 1 1 1 code t := by rw [Safety.rangeSafe.eq_1]; simp
    rw [Safety.rangeSafe.eq_1]
    simp only [Nat.one_ne_zero,if_false,Nat.zero_lt_one,if_true,executed,Nat.zero_add]
    exact ⟨safe,endSafe⟩

/-- The accumulator after folding `count` keys starting at `key`. -/
def accFrom (rest : Bundle) (seq : Nat) (mem : RegionName → Nat → Cell Ext) :
    Nat → Nat → Values Ext .bf16 [seq,width] → Values Ext .bf16 [seq,width]
  | 0, _, acc => acc
  | count+1, key, acc => accFrom rest seq mem count (key+1) (nextAccumulator rest seq mem key acc)

theorem key_loop (rest : Bundle) (seq count key : Nat) (limit : key+count=seq)
    (bounds : RegionName → Nat) (hv : seq*width≤bounds "v") (hp : seq*seq≤bounds "probabilities")
    (s : State Ext) (acc : Values Ext .bf16 [seq,width])
    (regs : AccumulatorRegisters rest seq s acc) :
    ∃ t,
      AccumulatorRegisters rest seq t (accFrom rest seq s.mem count key acc) ∧
      range rest.M "key" key seq 1 (keyCode seq width) s=some t ∧
      Safety.rangeSafe rest.M bounds "key" key seq 1 (keyCode seq width) s := by
  induction count generalizing key s acc with
  | zero =>
    have eq : key=seq := by omega
    subst eq
    refine ⟨s,regs,?_,?_⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
  | succ count ih =>
    have inside : key<seq := by omega
    have nextRegs := key_registers rest seq key s acc regs
    have mem := key_memory rest seq key s acc regs
    obtain ⟨t,finalRegs,executed,safeTail⟩ := ih (key+1) (by omega) (keyStage rest seq key s acc regs).val
      (nextAccumulator rest seq s.mem key acc) nextRegs
    have oneSafe := key_safe rest seq key inside bounds hv hp s acc regs
    rw [mem] at finalRegs
    refine ⟨t,finalRegs,?_,?_⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,(keyStage rest seq key s acc regs).property,
        bind,Option.bind,executed]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,(keyStage rest seq key s acc regs).property]
      exact ⟨oneSafe,safeTail⟩

theorem original_head (rest : Bundle) (seq : Nat) (positive : 0<seq) (bounds : RegionName → Nat)
    (hq : seq*width≤bounds "q") (hk : seq*width≤bounds "k")
    (hv : seq*width≤bounds "v") (hy : seq*width≤bounds "out")
    (s : State Ext) (ready : Ready rest seq s) :
    ∃ t, run rest.M (headBody Bool.false seq width) (s.setReg "head" .nat [] (fun _=>0))=some t ∧
      Safety.traceSafeList rest.M bounds (headBody Bool.false seq width) (s.setReg "head" .nat [] (fun _=>0)) ∧
      ∀ i : TileIndex [seq,width], t.mem "out" (i.1.val*width+i.2.1.val)=
        Cell.mk .bf16 (originalResult rest seq s.mem i) := by
  have pRegs : ProbabilityRegisters rest seq (scoresStage rest seq positive s ready).val :=
    scores_registers rest seq positive s ready
  have pMem := scores_memory rest seq positive s ready
  have startSafe := scores_safe rest seq positive bounds hq hk s ready
  have endSafe := original_safe rest seq bounds hv hy _ pRegs
  refine ⟨(originalStage rest seq _ pRegs).val,?_,?_,?_⟩
  · rw [original_code]
    exact seq_run _ _ _ _ _ _ (scoresStage rest seq positive s ready).property
      (originalStage rest seq _ pRegs).property
  · rw [original_code]
    exact seq_safe _ _ _ _ _ _ (scoresStage rest seq positive s ready).property startSafe endSafe
  · intro i
    have word := original_written rest seq _ pRegs i
    rw [pMem] at word
    exact word

theorem candidate_head (rest : Bundle) (seq : Nat) (positive : 0<seq) (bounds : RegionName → Nat)
    (hq : seq*width≤bounds "q") (hk : seq*width≤bounds "k")
    (hv : seq*width≤bounds "v") (hy : seq*width≤bounds "out")
    (hp : seq*seq≤bounds "probabilities")
    (s : State Ext) (ready : Ready rest seq s) :
    ∃ t mem,
      (∀ i : TileIndex [seq,seq], mem "probabilities" (i.1.val*seq+i.2.1.val)=
        Cell.mk .bf16 (narrowProbabilities rest seq s.mem i)) ∧
      (∀ k, mem "v" k=s.mem "v" k) ∧
      run rest.M (headBody Bool.true seq width) (s.setReg "head" .nat [] (fun _=>0))=some t ∧
      Safety.traceSafeList rest.M bounds (headBody Bool.true seq width) (s.setReg "head" .nat [] (fun _=>0)) ∧
      ∀ i : TileIndex [seq,width], t.mem "out" (i.1.val*width+i.2.1.val)=
        Cell.mk .bf16 (accFrom rest seq mem seq 0 (zeroAccumulator rest seq) i) := by
  have pRegs : ProbabilityRegisters rest seq (scoresStage rest seq positive s ready).val :=
    scores_registers rest seq positive s ready
  have pMem := scores_memory rest seq positive s ready
  have firstRegs := init_registers rest seq _ pRegs
  obtain ⟨t,finalRegs,executed,safe⟩ := key_loop rest seq seq 0 (by omega) bounds hv hp
    (initStage rest seq _ pRegs).val (zeroAccumulator rest seq) firstRegs
  refine ⟨(finishStage rest seq t _ finalRegs).val,(initStage rest seq _ pRegs).val.mem,?_,?_,?_,?_,?_⟩
  · intro i
    have word := probabilities_written rest seq _ pRegs i
    rw [pMem] at word
    exact word
  · intro k
    rw [init_frame rest seq _ pRegs "v" k (by decide),pMem]
  · rw [candidate_code]
    refine seq_run _ _ _ _ _ _ (scoresStage rest seq positive s ready).property
      (seq_run _ _ _ _ _ _ (initStage rest seq _ pRegs).property ?_)
    change run rest.M ([naturalLoop "key" seq (keyCode seq width)]++candidateFinish seq width)
      (initStage rest seq _ pRegs).val=some _
    exact seq_run _ _ _ _ _ _ (range_run _ _ _ _ _ _ executed) (finishStage rest seq t _ finalRegs).property
  · rw [candidate_code]
    refine seq_safe _ _ _ _ _ _ (scoresStage rest seq positive s ready).property
      (scores_safe rest seq positive bounds hq hk s ready) ?_
    refine seq_safe _ _ _ _ _ _ (initStage rest seq _ pRegs).property (init_safe rest seq bounds hp _ pRegs) ?_
    change Safety.traceSafeList rest.M bounds ([naturalLoop "key" seq (keyCode seq width)]++
      candidateFinish seq width) (initStage rest seq _ pRegs).val
    exact seq_safe _ _ _ _ _ _ (range_run _ _ _ _ _ _ executed) (range_safe _ _ _ _ _ _ safe)
      (finish_safe rest seq bounds hy t _ finalRegs)
  · intro i
    exact candidate_written rest seq t _ finalRegs i

theorem run_original (rest : Bundle) (seq : Nat) (positive : 0<seq) (bounds : RegionName → Nat)
    (hq : seq*width≤bounds "q") (hk : seq*width≤bounds "k")
    (hv : seq*width≤bounds "v") (hy : seq*width≤bounds "out") (s : State Ext) :
    ∃ t, run rest.M (source Bool.false seq width).surfaceBody s=some t ∧
      Safety.traceSafeList rest.M bounds (source Bool.false seq width).surfaceBody s ∧
      ∀ i : TileIndex [seq,width], t.mem "out" (i.1.val*width+i.2.1.val)=
        Cell.mk .bf16 (originalResult rest seq s.mem i) := by
  have ready := OnExt.setup_ready rest.M rest.dot16 rest.ok16 seq width s
  have mem := setup_mem rest seq s
  obtain ⟨t,ran,safe,word⟩ := original_head rest seq positive bounds hq hk hv hy _ ready
  obtain ⟨ranHead,safeHead⟩ := head_range_one rest.M bounds (headBody Bool.false seq width) _ t ran safe
  rw [mem] at word
  refine ⟨t,?_,?_,word⟩
  · rw [source_setup]
    exact seq_run _ _ _ _ _ _ (OnExt.setupExecution rest.M rest.dot16 rest.ok16 seq width s).property ranHead
  · rw [source_setup]
    exact seq_safe _ _ _ _ _ _ (OnExt.setupExecution rest.M rest.dot16 rest.ok16 seq width s).property
      (setup_safe rest seq bounds s) safeHead

theorem run_candidate (rest : Bundle) (seq : Nat) (positive : 0<seq) (bounds : RegionName → Nat)
    (hq : seq*width≤bounds "q") (hk : seq*width≤bounds "k")
    (hv : seq*width≤bounds "v") (hy : seq*width≤bounds "out")
    (hp : seq*seq≤bounds "probabilities") (s : State Ext) :
    ∃ t mem,
      (∀ i : TileIndex [seq,seq], mem "probabilities" (i.1.val*seq+i.2.1.val)=
        Cell.mk .bf16 (narrowProbabilities rest seq s.mem i)) ∧
      (∀ k, mem "v" k=s.mem "v" k) ∧
      run rest.M (source Bool.true seq width).surfaceBody s=some t ∧
      Safety.traceSafeList rest.M bounds (source Bool.true seq width).surfaceBody s ∧
      ∀ i : TileIndex [seq,width], t.mem "out" (i.1.val*width+i.2.1.val)=
        Cell.mk .bf16 (accFrom rest seq mem seq 0 (zeroAccumulator rest seq) i) := by
  have ready := OnExt.setup_ready rest.M rest.dot16 rest.ok16 seq width s
  have mem := setup_mem rest seq s
  obtain ⟨t,m,probs,frame,ran,safe,word⟩ := candidate_head rest seq positive bounds hq hk hv hy hp _ ready
  obtain ⟨ranHead,safeHead⟩ := head_range_one rest.M bounds (headBody Bool.true seq width) _ t ran safe
  rw [mem] at probs frame
  refine ⟨t,m,probs,frame,?_,?_,word⟩
  · rw [source_setup]
    exact seq_run _ _ _ _ _ _ (OnExt.setupExecution rest.M rest.dot16 rest.ok16 seq width s).property ranHead
  · rw [source_setup]
    exact seq_safe _ _ _ _ _ _ (OnExt.setupExecution rest.M rest.dot16 rest.ok16 seq width s).property
      (setup_safe rest seq bounds s) safeHead

end
end VeriTile.Triton.FP.AttentionBF16Accum.Ported
