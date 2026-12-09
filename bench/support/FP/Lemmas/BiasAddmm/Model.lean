import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph
open VeriTile Triton FP.Structural FP.DenseRoundtrip FP.PointwiseScratch
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false
abbrev Carrier := VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.Carrier
abbrev value16 := VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.value16
abbrev value32 := VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.value32

def accValues (M : Algebra Carrier) : (batch : TileShape) → {m k n : Nat} →
    Values Carrier .bf16 (batch++[m,k]) → Values Carrier .bf16 (batch++[k,n]) →
    Values Carrier .real (batch++[m,n]) → Values Carrier .real (batch++[m,n])
  | [],_,k,_,a,b,c => fun (row,col,_) =>
      (List.finRange k).foldl (fun acc t =>
        M.binary (some .fp32) .fp32 .add acc (M.binary (some .fp32) .fp32 .mul
          (M.cast (some .fp32) .bf16 .fp32 (a (row,t,PUnit.unit)))
          (M.cast (some .fp32) .bf16 .fp32 (b (t,col,PUnit.unit)))))
        (c (row,col,PUnit.unit))
  | _::rest,_,_,_,a,b,c => fun (i,j) => accValues M rest (fun ix=>a (i,ix)) (fun ix=>b (i,ix)) (fun ix=>c (i,ix)) j

/-- The explicit software dot accumulator starts with its supplied FP32 seed
and performs the same ordered FP32 products/additions as the scalar dot. -/
def model (rest : Algebra Carrier) : Algebra Carrier :=
  let base := VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.model rest
  {base with dotAcc := fun p l r d opts {batch} {m} {k} {n} => match l,r,d with
    | .bf16,.bf16,.real => fun a b c =>
        if opts={} then some (accValues base batch a b c)
        else base.dotAcc p .bf16 .bf16 .real opts a b c
    | l,r,d => base.dotAcc p l r d opts }

theorem dot_supported (rest : Algebra Carrier) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Carrier .bf16 [m,k]) (b : Values Carrier .bf16 [k,n]) :
    (model rest).dotTyped p .bf16 .bf16 .fp32 {} (batch:=[]) a b =
      some (VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values
        (VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar
          (VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.word rest)) .bf16 .bf16 [] a b) :=
  VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.dot_supported rest p a b

theorem acc_supported (rest : Algebra Carrier) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Carrier .bf16 [m,k]) (b : Values Carrier .bf16 [k,n]) (c : Values Carrier .real [m,n]) :
    (model rest).dotAcc p .bf16 .bf16 .real {} (batch:=[]) a b c =
      some (accValues (VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.model rest) [] a b c) := by
  simp [model]
#axiomsClean dot_supported
#axiomsClean acc_supported
end
end VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph

