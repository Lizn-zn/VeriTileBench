import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.MaskFill.SourceGraph.Generic
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def source (fill : Bool) (heads seq depth : Nat) : ComputeKernel :=
  if fill then candidateSource heads seq depth else originalSource heads seq depth

end
end VeriTile.Bench.Lemmas.MaskFill.SourceGraph.Generic

