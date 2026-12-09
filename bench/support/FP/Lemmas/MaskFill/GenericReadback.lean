import bench.support.FP.SiluExpansion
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
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.MaskFill.SourceGraph.Generic
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

def qValues (mem : RegionName → Nat → Cell Carrier) (seq depth head : Nat) : Values Carrier .bf16 [seq,depth] :=
  fun i=>Cell.read .bf16 (mem "q" ((head*seq+i.1.val)*depth+i.2.1.val))
def kValues (mem : RegionName → Nat → Cell Carrier) (seq depth head : Nat) : Values Carrier .bf16 [depth,seq] :=
  fun i=>Cell.read .bf16 (mem "k" ((head*seq+i.2.1.val)*depth+i.1.val))
def vValues (mem : RegionName → Nat → Cell Carrier) (seq depth head : Nat) : Values Carrier .bf16 [seq,depth] :=
  fun i=>Cell.read .bf16 (mem "v" ((head*seq+i.1.val)*depth+i.2.1.val))

def dotValues (rest : Algebra Carrier) (dot : DotOracle) (supported : DotSupport rest dot) {rows cols width : Nat}
    (a : Values Carrier .bf16 [rows,width]) (b : Values Carrier .bf16 [width,cols]) := dot a b

def scores (rest : Algebra Carrier) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (mem : RegionName → Nat → Cell Carrier) (seq depth head : Nat) :
    Values Carrier .real [seq,seq] :=
  let projected:=dotValues rest dot supported (qValues mem seq depth head) (kValues mem seq depth head)
  fun i=>
    let scaled:=rest.binary (some .fp32) .real .mul
      (rest.cast (some .fp32) .bf16 .real (rest.cast none .fp32 .bf16 (projected i))) (scale rest dot supported)
    let masked:=if fill then (if i.1.val < i.2.1.val then rest.negInf else scaled)
      else rest.binary (some .fp32) .real .add scaled
        (if i.1.val < i.2.1.val then rest.negInf else rest.literal (some .fp32) .real 0)
    rest.cast (some .fp32) .real .real masked

def probabilities (rest : Algebra Carrier) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (mem : RegionName → Nat → Cell Carrier) (seq depth head : Nat) :
    Values Carrier .bf16 [seq,seq] :=
  let s:=scores rest dot supported fill mem seq depth head
  let maximum:=rest.reduceMax (some .fp32) (shape:=[seq,seq]) 1 Bool.true s
  let e:=fun i : TileIndex [seq,seq]=>
    rest.unary (some .fp32) .exp
      (rest.binary (some .fp32) .real .sub (s i) (maximum (i.1,(0 : Fin 1),PUnit.unit)))
  let total:=rest.reduceSum (some .fp32) (shape:=[seq,seq]) 1 Bool.true e
  fun i=>rest.cast none .real .bf16
    (rest.binary (some .fp32) .real .div (e i) (total (i.1,(0 : Fin 1),PUnit.unit)))

def resultValues (rest : Algebra Carrier) (dot : DotOracle) (supported : DotSupport rest dot) (fill : Bool) (mem : RegionName → Nat → Cell Carrier) (seq depth head : Nat) :
    Values Carrier .bf16 [seq,depth] :=
  fun i=>rest.cast none .fp32 .bf16
    (dotValues rest dot supported (probabilities rest dot supported fill mem seq depth head) (vValues mem seq depth head) i)

end
end VeriTile.Bench.Lemmas.MaskFill.SourceGraph.Generic

