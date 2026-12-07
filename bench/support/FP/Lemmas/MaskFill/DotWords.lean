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
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
abbrev dotScalar (rest : Algebra Carrier) :=
  VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar
    (VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.word rest)
theorem dotScalar_zero (rest : Algebra Carrier) : (dotScalar rest).literal (some .fp32) .fp32 0=value32 zero32 :=
  VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.base_zero rest
theorem carrier_fold (rest : Algebra Carrier) {n : Nat} (xs : List (Fin n))
    (a b : Fin n → FP.Value .bf16) (seed : FP.Value .fp32) :
    xs.foldl (fun acc k=>(dotScalar rest).binary (some .fp32) .fp32 .add acc
      ((dotScalar rest).binary (some .fp32) .fp32 .mul
        ((dotScalar rest).cast (some .fp32) .bf16 .fp32 (value16 (a k)))
        ((dotScalar rest).cast (some .fp32) .bf16 .fp32 (value16 (b k))))) (value32 seed)=
      value32 (xs.foldl (fun acc k=>FP.add .ieeeValue acc
        (FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue (a k)) (FP.cast .fp32 .ieeeValue (b k)))) seed) := by
  induction xs generalizing seed with
  | nil => rfl
  | cons k xs ih =>
    rw [List.foldl_cons,List.foldl_cons]
    have step : (dotScalar rest).binary (some .fp32) .fp32 .add (value32 seed)
      ((dotScalar rest).binary (some .fp32) .fp32 .mul
        ((dotScalar rest).cast (some .fp32) .bf16 .fp32 (value16 (a k)))
        ((dotScalar rest).cast (some .fp32) .bf16 .fp32 (value16 (b k))))=
      value32 (FP.add .ieeeValue seed (FP.mul .ieeeValue (FP.cast .fp32 .ieeeValue (a k)) (FP.cast .fp32 .ieeeValue (b k)))) := rfl
    rw [step]
    exact ih _

theorem ordered_words (rest : Algebra Carrier) {rows cols width : Nat}
    (a : Values Carrier .bf16 [rows,width]) (b : Values Carrier .bf16 [width,cols])
    (row : Fin rows) (col : Fin cols) (x w : Fin width → FP.Value .bf16)
    (left : ∀ k,a (row,k,PUnit.unit)=value16 (x k))
    (right : ∀ k,b (k,col,PUnit.unit)=value16 (w k)) :
    VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values (dotScalar rest)
      .bf16 .bf16 [] a b (row,col,PUnit.unit)=value32 (wordDot width x w) := by
  simp only [VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values,toFloat,left,right,dotScalar_zero]
  exact carrier_fold rest _ x w _

#axiomsClean dotScalar_zero
#axiomsClean carrier_fold
#axiomsClean ordered_words
end
end VeriTile.Bench.Lemmas.MaskFill.SourceGraph

