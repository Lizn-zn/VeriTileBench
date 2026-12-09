import bench.support.FP.DenseTile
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
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.OnlineSoftmax
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph (Carrier value16 value32)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 5000000

def dot32 {m k n : Nat} (a : Values Carrier .real [m,k]) (b : Values Carrier .real [k,n]) :
    Values Carrier .real [m,n] :=
  fun (row,col,_)=>value32 ((List.finRange k).foldl
    (fun acc i=>FP.add .ieeeValue acc (FP.mul .ieeeValue (a (row,i,PUnit.unit)).2 (b (i,col,PUnit.unit)).2)) zero32)

def profile (rest : Algebra Carrier) : Algebra Carrier :=
  let base := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.model rest
  {base with dot := fun p {batch} {m k n} =>
    match batch with
    | [] => fun a b=>some (dot32 a b)
    | x::xs => base.dot p (batch:=x::xs) (m:=m) (k:=k) (n:=n)}

theorem dot32_available (rest : Algebra Carrier) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Carrier .real [m,k]) (b : Values Carrier .real [k,n]) :
    (profile rest).dot p (batch:=[]) a b=some (dot32 a b) := rfl

def dot16 (rest : Algebra Carrier) : Generic.DotOracle :=
  fun a b=>VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values
    (VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar
      (VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.word rest)) .bf16 .bf16 [] a b

theorem dot16_available (rest : Algebra Carrier) : Generic.DotSupport (profile rest) (dot16 rest) := by
  intro p m k n a b
  exact dot_supported rest p a b

#axiomsClean dot32_available
#axiomsClean dot16_available
end
end VeriTile.Triton.FP.OnlineSoftmax

