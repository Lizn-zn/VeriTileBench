import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtRegisters
import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.ExtSafety

namespace VeriTile.Triton.FP.OnlineSoftmax.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 17000
set_option maxHeartbeats 14000000
set_option linter.unusedSimpArgs false

theorem block_loop (rest : Algebra Ext) (head : Nat) (validHead : head<16)
    (bounds : RegionName → Nat) (hk : 131072≤bounds "k") (hv : 131072≤bounds "v")
    (invariant : Nat → State Ext → Accumulator → Prop)
    (preserved : ∀ block<4, ∀ s acc (given : BlockRegisters rest head acc s),
      invariant block s acc →
      invariant (block+1) (blockStage rest head block acc s given).val
        (nextAccumulator rest head block acc s given))
    (block : Nat) (remaining : block≤4) (s : State Ext) (acc : Accumulator)
    (given : BlockRegisters rest head acc s) (inv : invariant block s acc) :
    ∃ t final,
      range (profile rest) "block" block 4 1 (blockBody 16 64 128) s=some t ∧
      Safety.rangeSafe (profile rest) bounds "block" block 4 1 (blockBody 16 64 128) s ∧
      BlockRegisters rest head final t ∧ t.mem=s.mem ∧ invariant 4 t final := by
  by_cases atBlock : block<4
  · let next := blockStage rest head block acc s given
    let data := nextAccumulator rest head block acc s given
    have readyNext : BlockRegisters rest head data next.val := block_registers rest head block acc s given
    have invNext := preserved block atBlock s acc given inv
    obtain ⟨t,final,ran,safe,isReady,mem,chosen⟩ :=
      block_loop rest head validHead bounds hk hv invariant preserved
        (block+1) (by omega) next.val data readyNext invNext
    refine ⟨t,final,?_,?_,isReady,mem.trans (block_memory rest head block acc s given),chosen⟩
    · rw [range.eq_1]
      simpa only [Nat.one_ne_zero,if_false,atBlock,if_true,bind,Option.bind,next.property] using ran
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,atBlock,if_true,next.property]
      exact ⟨block_safe rest head validHead bounds block atBlock hk hv s acc given,safe⟩
  · have atEnd : block=4 := by omega
    subst block
    refine ⟨s,acc,?_,?_,given,rfl,inv⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 4-block
decreasing_by omega


end
end VeriTile.Triton.FP.OnlineSoftmax.Rounded
