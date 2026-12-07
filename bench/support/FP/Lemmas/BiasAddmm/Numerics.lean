import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

def base (rest : Algebra Carrier) :=
  VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar
    (VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.word rest)

theorem base_zero (rest : Algebra Carrier) : (base rest).literal (some .fp32) .fp32 0=value32 (FP.Value.zero .fp32) := by
  simp [base,VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar,
    VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.word]

#axiomsClean base_zero
end
end VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph

