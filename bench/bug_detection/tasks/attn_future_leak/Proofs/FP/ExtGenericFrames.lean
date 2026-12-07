import bench.bug_detection.tasks.attn_future_leak.Proofs.FP.ExtGenericReadback
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Model
namespace VeriTile.Bench.BugDetection.attn_future_leak.SourceGraph.OnExt
open VeriTile.Bench.Lemmas.CausalMaskAttention VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph hiding Carrier dot_supported model value16 value32
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

theorem body_frame (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (heads seq depth head : Nat) (positive : 0<seq)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) (q : RegionName) (offset : Nat)
    (outside : q≠"out" ∨ ∀ i : TileIndex [seq,depth], headOffset heads depth head i≠offset) :
    (bodyExecution rest dot supported fill heads seq depth head positive initial ready).val.mem q offset=initial.mem q offset := by
  rw [body_memory]
  apply State.scatter_frame
  rcases outside with h|h
  · exact Or.inl h
  · exact Or.inr (fun i _=>(h i).symm)
#axiomsClean body_frame

theorem body_after_zero (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (heads seq depth head : Nat)
    (positive : 0<seq) (depthPositive : 0<depth) (headPositive : 0<head)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (bodyExecution rest dot supported fill heads seq depth head positive initial ready).val.mem "out" 0=initial.mem "out" 0 := by
  apply body_frame rest dot supported fill heads seq depth head positive initial ready "out" 0
  right
  intro i equal
  have groupPositive : 0 < i.1.val*heads+head := by omega
  have productPositive := Nat.mul_pos groupPositive depthPositive
  simp only [headOffset] at equal
  omega
#axiomsClean body_after_zero

theorem body_zero (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (heads seq depth : Nat)
    (positive : 0<seq) (headsPositive : 0<heads) (depthPositive : 0<depth)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (bodyExecution rest dot supported fill heads seq depth 0 positive initial ready).val.mem "out" 0=
      Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 (⟨0,positive⟩,⟨0,depthPositive⟩,PUnit.unit)) := by
  rw [body_memory]
  have fact:=State.scatter_readback "out" (headOffset heads depth 0)
    (fun i=>Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 i)) initial
    ((⟨0,positive⟩ : Fin seq),(⟨0,depthPositive⟩ : Fin depth),PUnit.unit)
    (headOffset_injective heads seq depth 0 headsPositive depthPositive)
  simpa only [headOffset,Fin.val_mk,Nat.zero_mul,Nat.zero_add,Nat.add_zero] using fact
#axiomsClean body_zero

theorem loop_after_zero (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (heads seq depth start count : Nat)
    (positive : 0<seq) (depthPositive : 0<depth) (startPositive : 0<start)
    (initial : State Ext) (ready : Ready rest dot supported seq depth initial) :
    (loopExecution rest dot supported fill heads seq depth start count positive initial ready).val.mem "out" 0=initial.mem "out" 0 := by
  inline_lets =>
    induction count generalizing start initial with
    | zero=>rfl
    | succ count ih=>
      let next:=bodyExecution rest dot supported fill heads seq depth start positive initial ready
      have nextReady:=body_ready rest dot supported fill heads seq depth start positive initial ready
      change (loopExecution rest dot supported fill heads seq depth (start+1) count positive next.val nextReady).val.mem "out" 0=initial.mem "out" 0
      exact (ih (start+1) (by omega) next.val nextReady).trans
        (body_after_zero rest dot supported fill heads seq depth start positive depthPositive startPositive initial ready)
#axiomsClean loop_after_zero

theorem execution_zero (rest : Algebra Ext) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (heads seq depth : Nat)
    (positive : 0<seq) (depthPositive : 0<depth) (initial : State Ext) :
    (execution rest dot supported fill (heads+1) seq depth positive initial).val.mem "out" 0=
      Cell.mk .bf16 (resultValues rest dot supported fill initial.mem seq depth 0 (⟨0,positive⟩,⟨0,depthPositive⟩,PUnit.unit)) := by
  inline_lets =>
    let start:=setupExecution rest dot supported seq depth initial
    have ready:=setup_ready rest dot supported seq depth initial
    let next:=bodyExecution rest dot supported fill (heads+1) seq depth 0 positive start.val ready
    have nextReady:=body_ready rest dot supported fill (heads+1) seq depth 0 positive start.val ready
    change (loopExecution rest dot supported fill (heads+1) seq depth 1 heads positive next.val nextReady).val.mem "out" 0=_
    have tail:=loop_after_zero rest dot supported fill (heads+1) seq depth 1 heads positive depthPositive (by omega) next.val nextReady
    have first:=body_zero rest dot supported fill (heads+1) seq depth positive (by omega) depthPositive start.val ready
    exact tail.trans first
#axiomsClean execution_zero
end
end VeriTile.Bench.BugDetection.attn_future_leak.SourceGraph.OnExt
