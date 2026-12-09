import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.Lemmas.BiasAddmm.Model
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 4000000
abbrev Carrier := VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.Carrier
abbrev value16 := VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.value16
abbrev value32 := VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.value32
abbrev base := VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.model

def reductionIndex {shape : TileShape} (ax : Fin shape.length) : (keep : Bool) →
    TileIndex (TileShape.reduceShape shape ax keep) → Fin (TileShape.axisDim shape ax) → TileIndex shape
  | Bool.false=>TileShape.insertAxisIndex shape ax
  | Bool.true=>TileShape.replaceAxisIndex shape ax

def sumValues {shape : TileShape} (ax : Fin shape.length) (keep : Bool)
    (a : Values Carrier .real shape) : Values Carrier .real (TileShape.reduceShape shape ax keep) :=
  fun out=>value32 ((List.finRange (TileShape.axisDim shape ax)).foldl
    (fun acc k=>FP.add .ieeeValue acc (a (reductionIndex ax keep out k)).2) (FP.Value.zero .fp32))
def maxValues {shape : TileShape} (ax : Fin shape.length) (keep : Bool)
    (a : Values Carrier .real shape) : Values Carrier .real (TileShape.reduceShape shape ax keep) :=
  fun out=>value32 ((List.finRange (TileShape.axisDim shape ax)).foldl
    (fun acc k=>FP.MaximumExact.maximumValue acc (a (reductionIndex ax keep out k)).2) (FP.Value.infinity .fp32 Bool.true))

def expResidual (rest : Algebra Carrier) : FP.ExponentialExact.Residual .ptxEx2Approx :=
  ⟨fun x=>(rest.unary (some .fp32) .exp (value32 x)).2,
   fun _=>⟨FP.Value.qNaN .fp32,by decide +kernel⟩⟩

def scaleWord : FP.Value .fp32 := FP.Value.ofBits .fp32 0x3db504f3
/-- The fixed source power constant has this explicit selected FP32 software
profile. No claim about a native pow implementation is needed or asserted. -/
def model (rest : Algebra Carrier) : Algebra Carrier :=
  let b:=base rest
  {b with
    literal:=fun p d x=>
      if x=128 then value32 (FP.Value.ofBits .fp32 0x43000000)
      else if x= -1/2 then value32 (FP.Value.ofBits .fp32 0xbf000000)
      else b.literal p d x
    negInf:=value32 (FP.Value.infinity .fp32 Bool.true)
    binary:=fun p d op a c=>
      match d,op with
      | .real,.sub | .fp32,.sub=>value32 (FP.sub .ieeeValue a.2 c.2)
      | .real,.div | .fp32,.div=>value32 (FP.div .ieeeValue a.2 c.2)
      | .real,.max | .fp32,.max=>value32 (FP.MaximumExact.maximumValue a.2 c.2)
      | .real,.pow | .fp32,.pow=>
          if a.2.bits.toNat=0x43000000 ∧ c.2.bits.toNat=0xbf000000 then value32 scaleWord
          else b.binary p d op a c
      | _,_=>b.binary p d op a c
    unary:=fun p op a=>match op with
      | .exp=>value32 (FP.ExponentialExact.tlExp (expResidual rest) a.2)
      | _=>b.unary p op a
    reduceMax:=fun _ {shape} ax keep a=>maxValues ax keep a
    reduceSum:=fun _ {shape} ax keep a=>sumValues ax keep a}

theorem dot_supported (rest : Algebra Carrier) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Carrier .bf16 [m,k]) (b : Values Carrier .bf16 [k,n]) :
    (model rest).dotTyped p .bf16 .bf16 .fp32 {} (batch:=[]) a b=
      some (VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values
        (VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.scalar
          (VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.word rest)) .bf16 .bf16 [] a b) :=
  VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.dot_supported rest p a b

#axiomsClean dot_supported
end
end VeriTile.Bench.Lemmas.MaskFill.SourceGraph

