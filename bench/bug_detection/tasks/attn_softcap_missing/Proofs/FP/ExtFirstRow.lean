import bench.bug_detection.tasks.attn_softcap_missing.Proofs.FP.ExtGenericFrames
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Model
namespace VeriTile.Bench.BugDetection.attn_softcap_missing.SourceGraph.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

theorem head_at_offset (heads seq depth head : Nat) (positive : 0<depth) (h : head<heads)
    (i : TileIndex [seq,depth]) : headOffset heads depth head i / depth % heads = head := by
  have quotient : (i.1.val*heads+head)*depth % depth=0 := by simp
  have division : ((i.1.val*heads+head)*depth+i.2.1.val)/depth = i.1.val*heads+head := by
    rw [Nat.mul_comm (i.1.val*heads+head) depth, Nat.mul_add_div positive]
    rw [Nat.div_eq_of_lt i.2.1.isLt, Nat.add_zero]
  rw [headOffset,division,Nat.add_mod]
  simp [Nat.mod_eq_of_lt h]

theorem body_outside_first (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (depthPositive : 0<depth) (hp : 0<head) (hl : head<heads) (i : TileIndex [seq,depth])
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (bodyExecution rest dot supported fill heads seq depth head positive initial ready).val.mem
      "out" (headOffset heads depth 0 i)=initial.mem "out" (headOffset heads depth 0 i) := by
  apply body_frame rest dot supported fill heads seq depth head positive initial ready
  right
  intro idx same
  have observed := congrArg (fun offset : Nat => offset/depth%heads) same
  simp only [head_at_offset heads seq depth head depthPositive hl,
    head_at_offset heads seq depth 0 depthPositive (by omega)] at observed
  omega

theorem body_first (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (heads seq depth : Nat) (positive : 0<seq) (headsPositive : 0<heads)
    (depthPositive : 0<depth) (i : TileIndex [seq,depth])
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (bodyExecution rest dot supported fill heads seq depth 0 positive initial ready).val.mem
        "out" (headOffset heads depth 0 i) =
      Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 i) := by
  rw [body_memory]
  exact State.scatter_readback "out" (headOffset heads depth 0)
    (fun j=>Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 j)) initial
    i (headOffset_injective heads seq depth 0 headsPositive depthPositive)

theorem loop_after_first (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (heads seq depth start count : Nat) (positive : 0<seq) (depthPositive : 0<depth)
    (startPositive : 0<start) (last : start+count≤heads) (i : TileIndex [seq,depth])
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (loopExecution rest dot supported fill heads seq depth start count positive initial ready).val.mem
      "out" (headOffset heads depth 0 i)=initial.mem "out" (headOffset heads depth 0 i) := by
  inline_lets =>
    induction count generalizing start initial with
    | zero=>rfl
    | succ count ih=>
      let next:=bodyExecution rest dot supported fill heads seq depth start positive initial ready
      have nextReady:=body_ready rest dot supported fill heads seq depth start positive initial ready
      change (loopExecution rest dot supported fill heads seq depth (start+1) count positive next.val nextReady).val.mem
        "out" (headOffset heads depth 0 i)=initial.mem "out" (headOffset heads depth 0 i)
      exact (ih (start+1) (by omega) (by omega) next.val nextReady).trans
        (body_outside_first rest dot supported fill heads seq depth start positive depthPositive startPositive (by omega)
          i initial ready)

theorem setup_memory (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (seq depth : Nat) (initial : State Ext) :
    (setupExecution rest dot supported seq depth initial).val.mem=initial.mem := by
  cases fill <;> rfl

theorem execution_first (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot)
    (fill : Bool) (heads seq depth : Nat) (positive : 0<seq) (depthPositive : 0<depth)
    (i : TileIndex [seq,depth]) (initial : State Ext) :
    (execution rest dot supported fill (heads+1) seq depth positive initial).val.mem
        "out" (headOffset (heads+1) depth 0 i) =
      Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 i) := by
  inline_lets =>
    let start:=setupExecution rest dot supported seq depth initial
    have ready:=setup_ready rest dot supported seq depth initial
    let next:=bodyExecution rest dot supported fill (heads+1) seq depth 0 positive start.val ready
    have nextReady:=body_ready rest dot supported fill (heads+1) seq depth 0 positive start.val ready
    change (loopExecution rest dot supported fill (heads+1) seq depth 1 heads positive next.val nextReady).val.mem
        "out" (headOffset (heads+1) depth 0 i)=_
    have tail:=loop_after_first rest dot supported fill (heads+1) seq depth 1 heads positive depthPositive
      (by omega) (by omega) i next.val nextReady
    have first:=body_first rest dot supported fill (heads+1) seq depth positive (by omega) depthPositive i start.val ready
    have frozen := setup_memory rest dot supported fill seq depth initial
    rw [tail, first]
    exact congrArg (fun mem=>Cell.mk .bf16 (resultValues rest dot supported fill mem seq depth 0 i)) frozen

#axiomsClean head_at_offset
#axiomsClean body_outside_first
#axiomsClean body_first
#axiomsClean loop_after_first
#axiomsClean setup_memory
#axiomsClean execution_first
end
end VeriTile.Bench.BugDetection.attn_softcap_missing.SourceGraph.OnExt
