import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Model
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.MaskFill.ExtGenericLoop
import bench.support.FP.Lemmas.MaskFill.ExtGenericReadback
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.Model
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt
open VeriTile.Bench.RoundedExt (Ext)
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
end VeriTile.Bench.Lemmas.MaskFill.SourceGraph.OnExt

