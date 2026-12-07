import VeriTile.Triton.DSL.PythonConstants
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
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.AttentionNoMaxSub.SourceGraph
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 7000000

abbrev Carrier := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.Carrier
abbrev value16 := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.value16
abbrev value32 := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.value32

/-- A binary16 value is represented by its exactly widened FP32 word.
Round the exact rational at binary16 precision before widening it. -/
def roundedHalf (q : Rat) (negativeZero : Bool := Bool.false) : FP.Value .fp32 :=
  match DSL.PythonConstants.roundBinary 11 (-24) 15 q with
  | some v => FP.round .fp32 .ieeeValue v (if q=0 then negativeZero else decide (q<0))
  | none => FP.Value.infinity .fp32 (decide (q<0))

def asHalf (x : FP.Value .fp32) : FP.Value .fp32 :=
  match x.decode with
  | .finite negative mag => roundedHalf (if negative then -mag else mag) negative
  | .infinity negative => FP.Value.infinity .fp32 negative
  | .nan .. => FP.Value.qNaN .fp32

/-- A binary16 sum rounds every actual addition once from exact rational
arithmetic and carries the ordinary signed-zero/infinity/NaN behavior. -/
def addHalf (x y : FP.Value .fp32) : FP.Value .fp32 :=
  match x.decode, y.decode with
  | .nan .., _ | _, .nan .. => FP.Value.qNaN .fp32
  | .infinity u, .infinity v => if u=v then FP.Value.infinity .fp32 u else FP.Value.qNaN .fp32
  | .infinity u, _ | _, .infinity u => FP.Value.infinity .fp32 u
  | .finite u a, .finite v b =>
      roundedHalf ((if u then -a else a) + (if v then -b else b)) (u && v)

def reduceIndex {shape : TileShape} (ax : Fin shape.length) : (keep : Bool) →
    TileIndex (TileShape.reduceShape shape ax keep) → Fin (TileShape.axisDim shape ax) → TileIndex shape
  | Bool.false => TileShape.insertAxisIndex shape ax
  | Bool.true => TileShape.replaceAxisIndex shape ax

def halfSum {shape : TileShape} (ax : Fin shape.length) (keep : Bool)
    (a : Values Carrier .fp16 shape) : Values Carrier .fp16 (TileShape.reduceShape shape ax keep) :=
  fun i => value32 ((List.finRange (TileShape.axisDim shape ax)).foldl
    (fun acc k => addHalf acc (a (reduceIndex ax keep i k)).2) zero32)

def model (rest : Algebra Carrier) : Algebra Carrier :=
  let base := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.model rest
  {base with
    cast := fun p source target x => match source, target with
      | .real, .fp16 => value32 (asHalf x.2)
      | .fp16, .real => value32 x.2
      | .fp16, .bf16 => value16 (FP.cast .bf16 .ieeeValue x.2)
      | _, _ => base.cast p source target x
    reduceSumTyped := fun p d {shape} ax keep =>
      match d with
      | .fp16 => fun a => some (halfSum ax keep a)
      | d => fun a => base.reduceSumTyped p d ax keep a}

end
end VeriTile.Bench.Lemmas.AttentionNoMaxSub.SourceGraph

