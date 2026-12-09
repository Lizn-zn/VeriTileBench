import bench.bug_detection.tasks.attn_gqa_tile_repeat.Proofs.FP.ExtGenericReadback
import bench.support.FP.Rounded.Model
namespace VeriTile.Bench.BugDetection.attn_gqa_tile_repeat.SourceGraph.OnExt
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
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
end
end VeriTile.Bench.BugDetection.attn_gqa_tile_repeat.SourceGraph.OnExt
