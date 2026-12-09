import bench.bug_detection.tasks.attn_window_ignored.Proofs.FP.ExtGenericReadback
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Model
namespace VeriTile.Bench.BugDetection.attn_window_ignored.SourceGraph.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 11000
set_option maxHeartbeats 6500000

theorem body_frame (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (heads seq depth head : Nat) (positive : 0 < seq)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) (offset : Nat)
    (outside : ∀ i : TileIndex [seq,depth], headOffset heads depth head i ≠ offset) :
    (bodyExecution rest dot supported fill heads seq depth head positive initial ready).val.mem "out" offset =
      initial.mem "out" offset := by
  rw [body_memory]
  exact State.scatter_frame "out" _ _ _ "out" offset (Or.inr (fun i _ => (outside i).symm)) initial

theorem different_head (heads seq depth head row : Nat) (depthPositive : 0 < depth) (nonzero : 0 < head)
    (headBound : head < heads) (i : TileIndex [seq,depth]) :
    headOffset heads depth head i ≠ row * heads * depth := by
  intro equal
  change (i.1.val*heads+head)*depth+i.2.1.val = row*heads*depth at equal
  have sameMod := congrArg (fun n => n % depth) equal
  have colZero : i.2.1.val = 0 := by
    simpa [Nat.add_mod, Nat.mul_mod, Nat.mod_eq_of_lt i.2.1.isLt] using sameMod
  simp only [colZero,Nat.add_zero] at equal
  have sameGroup := Nat.mul_right_cancel depthPositive equal
  have sameHead := congrArg (fun n => n % heads) sameGroup
  have impossible : head = 0 := by
    simpa [Nat.add_mod,Nat.mul_mod,Nat.mod_eq_of_lt headBound] using sameHead
  omega

theorem body_at (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (heads seq depth : Nat) (row : Fin seq) (positive : 0 < seq)
    (headsPositive : 0 < heads) (depthPositive : 0 < depth)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (bodyExecution rest dot supported fill heads seq depth 0 positive initial ready).val.mem "out" (row.val*heads*depth) =
      Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 (row,⟨0,depthPositive⟩,PUnit.unit)) := by
  rw [body_memory]
  have fact := State.scatter_readback "out" (headOffset heads depth 0)
    (fun i => Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 i)) initial
    (row,(⟨0,depthPositive⟩ : Fin depth),PUnit.unit) (headOffset_injective heads seq depth 0 headsPositive depthPositive)
  simpa only [headOffset,Fin.val_mk,Nat.add_zero] using fact

theorem loop_preserves_head_zero (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (heads seq depth start count row : Nat) (positive : 0 < seq) (depthPositive : 0 < depth)
    (startPositive : 0 < start) (bounded : start+count ≤ heads)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (loopExecution rest dot supported fill heads seq depth start count positive initial ready).val.mem "out" (row*heads*depth) =
      initial.mem "out" (row*heads*depth) := by
  inline_lets =>
    induction count generalizing start initial with
    | zero => rfl
    | succ count ih =>
      let next := bodyExecution rest dot supported fill heads seq depth start positive initial ready
      have nextReady := body_ready rest dot supported fill heads seq depth start positive initial ready
      change (loopExecution rest dot supported fill heads seq depth (start+1) count positive next.val nextReady).val.mem "out" (row*heads*depth) = _
      exact (ih (start+1) (by omega) (by omega) next.val nextReady).trans
        (body_frame rest dot supported fill heads seq depth start positive initial ready (row*heads*depth)
          (different_head heads seq depth start row depthPositive startPositive (by omega)))

theorem execution_at (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool)
    (heads seq depth : Nat) (row : Fin seq) (positive : 0 < seq) (depthPositive : 0 < depth) (initial : State Ext) :
    (execution rest dot supported fill (heads+1) seq depth positive initial).val.mem "out" (row.val*(heads+1)*depth) =
      Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 (row,⟨0,depthPositive⟩,PUnit.unit)) := by
  inline_lets =>
    let start := setupExecution rest dot supported seq depth initial
    have ready := setup_ready rest dot supported seq depth initial
    let next := bodyExecution rest dot supported fill (heads+1) seq depth 0 positive start.val ready
    have nextReady := body_ready rest dot supported fill (heads+1) seq depth 0 positive start.val ready
    change (loopExecution rest dot supported fill (heads+1) seq depth 1 heads positive next.val nextReady).val.mem "out" (row.val*(heads+1)*depth) = _
    have tail := loop_preserves_head_zero rest dot supported fill (heads+1) seq depth 1 heads row.val
      positive depthPositive (by decide) (by omega) next.val nextReady
    have first := body_at rest dot supported fill (heads+1) seq depth row positive (by omega) depthPositive start.val ready
    exact tail.trans first

#axiomsClean body_frame
#axiomsClean different_head
#axiomsClean body_at
#axiomsClean loop_preserves_head_zero
#axiomsClean execution_at
end
end VeriTile.Bench.BugDetection.attn_window_ignored.SourceGraph.OnExt
