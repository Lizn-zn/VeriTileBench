import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtBlockLoop
import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtHeadReadback
import bench.support.FP.KernelReplay

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 18000
set_option maxHeartbeats 14000000
set_option linter.unusedSimpArgs false

theorem run_head (rest : Algebra Ext) (head : Nat) (validHead : head<16)
    (bounds : RegionName → Nat) (hq : 131072≤bounds "q") (hk : 131072≤bounds "k")
    (hv : 131072≤bounds "v") (hy : 131072≤bounds "out")
    (s : State Ext) (setup : ready rest s)
    (invariant : Nat → State Ext → Accumulator → Prop)
    (initial : invariant 0 (initialStage rest head s setup).val (initialAccumulator rest))
    (preserved : ∀ block<4, ∀ prev acc (given : BlockRegisters rest head acc prev),
      invariant block prev acc →
      invariant (block+1) (blockStage rest head block acc prev given).val
        (nextAccumulator rest head block acc prev given)) :
    ∃ (t before : State Ext) (acc : Accumulator),
      run (profile rest) (candidateHead 16 64 128) (s.setReg "head" .nat [] (fun _=>head))=some t ∧
      Safety.traceSafeList (profile rest) bounds (candidateHead 16 64 128)
        (s.setReg "head" .nat [] (fun _=>head)) ∧
      ready rest t ∧ before.mem=s.mem ∧ invariant 4 before acc ∧
      (∀ i : TileIndex [64,128], t.mem "out" (OnExt.headOffset 16 128 head i)=
        Cell.mk .bf16 (selectedValue rest acc i)) ∧
      ∀ (region : RegionName) (off : Nat),
        (region≠"out" ∨ ∀ i : TileIndex [64,128], OnExt.headOffset 16 128 head i≠off) →
        t.mem region off=s.mem region off := by
  inline_lets =>
    let first := initialStage rest head s setup
    have prefixRegs := head_initial_regs rest head s setup
    obtain ⟨last,acc,ran,safe,regs,mem,property⟩ :=
      block_loop rest head validHead bounds hk hv invariant preserved 0 (by decide)
        first.val (initialAccumulator rest) prefixRegs initial
    have bind_run :
        step (profile rest) (.forRangeDyn "block" (.constNat 0) (.constNat 4) (.constNat 1)
          (blockBody 16 64 128)) first.val=some last := by
      simpa only [step,evalOp_unfold,bind,Option.bind] using ran
    let suffix := finishStage rest head acc last regs
    have sameMemory : last.mem=s.mem := mem.trans (head_init_memory rest head s setup)
    refine ⟨suffix.val,last,acc,?_,?_,?_,sameMemory,property,?_,?_⟩
    · rw [head_stages,run_append]
      simpa only [first.property,bind,Option.bind,run,bind_run] using suffix.property
    · rw [head_stages,Safety.traceSafeList_append]
      refine ⟨head_init_safe rest head validHead bounds hq s setup,?_⟩
      intro t prefixRun
      have same : t=first.val := Option.some.inj (prefixRun.symm.trans first.property)
      subst t
      simp only [Safety.traceSafeList,Safety.stepSafe,Safety.safeOp_unfold,evalOp_unfold,bind_run]
      exact ⟨⟨trivial,trivial,trivial,safe⟩,head_finish_safe rest head validHead bounds hy last acc regs⟩
    · exact finish_ready rest head acc last regs
    · intro i
      exact head_output rest head acc last regs i
    · intro region off outside
      exact (finish_frame rest head acc last regs region off outside).trans
        (congrFun (congrFun sameMemory region) off)

#axiomsClean run_head
end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
