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
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000

def scale (rest : Algebra Carrier) : Carrier :=
  (model rest).cast (some .fp32) .real .real
    ((model rest).binary (some .fp32) .real .pow ((model rest).literal (some .fp32) .real 128)
      ((model rest).literal (some .fp32) .real (-1/2)))

theorem scale_exact (rest : Algebra Carrier) : scale rest=value32 scaleWord := by
  norm_num [scale,model,base,VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.model,
    VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.model,
    VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.model,
    VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar]
  have word128 : (value32 (FP.Value.ofBits .fp32 0x43000000)).2.bits.toNat=0x43000000 := by decide +kernel
  have negativeHalf : (value32 (FP.Value.ofBits .fp32 0xbf000000)).2.bits.toNat=0xbf000000 := by decide +kernel
  simp only [word128,negativeHalf,not_true_eq_false,imp_false,not_false_eq_true,false_implies]

theorem literal_zero (rest : Algebra Carrier) (p : Option ComputeDType) :
    (model rest).literal p .real 0=value32 zero32 := by
  norm_num [model,base,VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.model,
    VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.model,
    VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.model,
    VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar,
    VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.word]
  intro impossible
  cases impossible

theorem cast_dot (rest : Algebra Carrier) (p : Option ComputeDType) (a : Carrier) :
    (model rest).cast p .fp32 .bf16 a=value16 (FP.cast .bf16 .ieeeValue a.2) := rfl
#axiomsClean scale_exact
#axiomsClean literal_zero
#axiomsClean cast_dot
end
end VeriTile.Bench.Lemmas.MaskFill.SourceGraph

