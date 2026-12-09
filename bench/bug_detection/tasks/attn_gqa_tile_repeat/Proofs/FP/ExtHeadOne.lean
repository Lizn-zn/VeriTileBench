import bench.bug_detection.tasks.attn_gqa_tile_repeat.Proofs.FP.ExtGenericFrames
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Model
namespace VeriTile.Bench.BugDetection.attn_gqa_tile_repeat.SourceGraph.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

theorem body_head_one (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (candidate : Bool) (heads seq depth : Nat) (seqPositive : 0 < seq)
    (headsPositive : 0 < heads) (depthPositive : 0 < depth)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (bodyExecution rest dot supported candidate heads seq depth 1 seqPositive initial ready).val.mem "out" depth =
      Cell.mk .bf16 (resultValues rest dot supported candidate initial.mem seq depth 1
        (⟨0,seqPositive⟩, ⟨0,depthPositive⟩, PUnit.unit)) := by
  rw [body_memory]
  have readback := State.scatter_readback "out" (headOffset heads depth 1)
    (fun i => Cell.mk .bf16 (resultValues rest dot supported candidate initial.mem seq depth 1 i))
    initial ((⟨0,seqPositive⟩ : Fin seq), (⟨0,depthPositive⟩ : Fin depth), PUnit.unit)
    (headOffset_injective heads seq depth 1 headsPositive depthPositive)
  simpa only [headOffset,Fin.val_mk,Nat.zero_mul,Nat.zero_add,Nat.one_mul,Nat.add_zero] using readback
#axiomsClean body_head_one

theorem later_heads_preserve_head_one (rest : Algebra Ext) (dot : DotOracle)
    (supported : DotSupport rest dot) (candidate : Bool) (heads seq depth start count : Nat)
    (seqPositive : 0 < seq) (depthPositive : 0 < depth) (after : 2 ≤ start)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (loopExecution rest dot supported candidate heads seq depth start count seqPositive initial ready).val.mem "out" depth =
      initial.mem "out" depth := by
  inline_lets =>
    induction count generalizing start initial with
    | zero => rfl
    | succ count ih =>
      let next := bodyExecution rest dot supported candidate heads seq depth start seqPositive initial ready
      let nextReady := body_ready rest dot supported candidate heads seq depth start seqPositive initial ready
      change (loopExecution rest dot supported candidate heads seq depth (start+1) count seqPositive next.val nextReady).val.mem "out" depth = _
      refine (ih (start+1) (by omega) next.val nextReady).trans ?_
      apply body_frame
      right
      intro i equal
      have headGreater : 1 < i.1.val * heads + start := by omega
      have greater := Nat.mul_lt_mul_of_pos_right headGreater depthPositive
      simp only [Nat.one_mul] at greater
      simp only [headOffset] at equal
      omega
#axiomsClean later_heads_preserve_head_one

def before_head_one (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (candidate : Bool) (heads seq depth : Nat) (seqPositive : 0 < seq) (initial : State Ext) :=
  let setup := setupExecution rest dot supported seq depth initial
  bodyExecution rest dot supported candidate heads seq depth 0 seqPositive setup.val
    (setup_ready rest dot supported seq depth initial)

theorem before_head_one_input (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (candidate : Bool) (heads seq depth : Nat) (seqPositive : 0 < seq)
    (initial : State Ext) (region : RegionName) (different : region ≠ "out") :
    (before_head_one rest dot supported candidate heads seq depth seqPositive initial).val.mem region = initial.mem region := by
  funext offset
  unfold before_head_one
  rw [body_frame rest dot supported candidate heads seq depth 0 seqPositive _ _ region offset (Or.inl different)]
  rfl
#axiomsClean before_head_one_input

theorem execution_head_one (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (candidate : Bool) (tailHeads seq depth : Nat) (seqPositive : 0 < seq) (depthPositive : 0 < depth)
    (initial : State Ext) :
    (execution rest dot supported candidate (tailHeads+2) seq depth seqPositive initial).val.mem "out" depth =
      Cell.mk .bf16 (resultValues rest dot supported candidate
        (before_head_one rest dot supported candidate (tailHeads+2) seq depth seqPositive initial).val.mem seq depth 1
        (⟨0,seqPositive⟩, ⟨0,depthPositive⟩, PUnit.unit)) := by
  inline_lets =>
    let pre := before_head_one rest dot supported candidate (tailHeads+2) seq depth seqPositive initial
    have preReady : Ready rest dot supported seq depth pre.val := by
      unfold pre before_head_one
      apply body_ready
    let next := bodyExecution rest dot supported candidate (tailHeads+2) seq depth 1 seqPositive pre.val preReady
    have nextReady := body_ready rest dot supported candidate (tailHeads+2) seq depth 1 seqPositive pre.val preReady
    change (loopExecution rest dot supported candidate (tailHeads+2) seq depth 2 tailHeads seqPositive next.val nextReady).val.mem "out" depth = _
    exact (later_heads_preserve_head_one rest dot supported candidate (tailHeads+2) seq depth 2 tailHeads
      seqPositive depthPositive (by omega) next.val nextReady).trans
      (body_head_one rest dot supported candidate (tailHeads+2) seq depth seqPositive (by omega) depthPositive pre.val preReady)
#axiomsClean execution_head_one
end
end VeriTile.Bench.BugDetection.attn_gqa_tile_repeat.SourceGraph.OnExt
