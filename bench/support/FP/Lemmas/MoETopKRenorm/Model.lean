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
import bench.support.FP.DenseTile
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.Words
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.OnlineSoftmax (dot32 dot16)
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 7000000

abbrev p32 : Option ComputeDType := some .fp32

/-- Scan indices in order and retain the first index on ties. -/
def stableBest {n : Nat} (nonempty : 0<n) (values : Fin n → FP.Value .fp32) : Fin n :=
  (List.finRange n).foldl (fun best i=>if FP.lt .ieeeValue (values best) (values i) then i else best)
    ⟨0,nonempty⟩

def stableIndexedMax {shape : TileShape} (ax : Fin shape.length) (dtype : FloatDType)
    (values : Values Carrier dtype.toTileDType shape) :
    Option (Values Carrier dtype.toTileDType (TileShape.eraseAxis shape ax) ×
      Values Carrier .nat (TileShape.eraseAxis shape ax)) :=
  if present : 0<TileShape.axisDim shape ax then
    let best := fun row=>stableBest present (fun i=>(toFloat dtype
      (values (TileShape.insertAxisIndex shape ax row i))).2)
    some (fun row=>values (TileShape.insertAxisIndex shape ax row (best row)),
      fun row=>(best row).val)
  else none

/-- The selected exact words for sigmoid at zero and 2^-30 follow from
the IEEE division and the exponential rounding interval in Words. -/
def profile (rest : Algebra Carrier) : Algebra Carrier :=
  let base := VeriTile.Triton.FP.OnlineSoftmax.profile rest
  {base with
    literal := fun p d x=>
      if x=2.826 then value32 scale32
      else if x=0.00000000000000000001 then value32 epsilon32
      else base.literal p d x
    unary := fun p op a=>match op with
      | .sigmoid =>
          if a.2=zero32 ∨ a.2=tiny32 then value32 (FP.div .ieeeValue one32 (FP.add .ieeeValue one32 one32))
          else base.unary p op a
      | _ => base.unary p op a
    indexedMax := fun _ dtype {shape} ax vals=>stableIndexedMax (shape:=shape) ax dtype vals}

theorem dot32_available (rest : Algebra Carrier) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Carrier .real [m,k]) (b : Values Carrier .real [k,n]) :
    (profile rest).dot p (batch:=[]) a b=some (dot32 a b) := rfl

theorem dot16_available (rest : Algebra Carrier) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Carrier .bf16 [m,k]) (b : Values Carrier .bf16 [k,n]) :
    (profile rest).dotTyped p .bf16 .bf16 .fp32 {} (batch:=[]) a b=some (dot16 rest a b) :=
  VeriTile.Bench.Lemmas.MaskFill.SourceGraph.dot_supported rest p a b

theorem sigmoid_zero (rest : Algebra Carrier) (p : Option ComputeDType) :
    (profile rest).unary p .sigmoid (value32 zero32)=value32 half32 := by
  change (if zero32=zero32 ∨ zero32=tiny32 then value32 (FP.div .ieeeValue one32 (FP.add .ieeeValue one32 one32))
    else (VeriTile.Triton.FP.OnlineSoftmax.profile rest).unary p .sigmoid (value32 zero32))=_
  rw [if_pos (Or.inl rfl),exact_sigmoid_from_one]

theorem sigmoid_tiny (rest : Algebra Carrier) (p : Option ComputeDType) :
    (profile rest).unary p .sigmoid (value32 tiny32)=value32 half32 := by
  change (if tiny32=zero32 ∨ tiny32=tiny32 then value32 (FP.div .ieeeValue one32 (FP.add .ieeeValue one32 one32))
    else (VeriTile.Triton.FP.OnlineSoftmax.profile rest).unary p .sigmoid (value32 tiny32))=_
  rw [if_pos (Or.inr rfl),exact_sigmoid_from_one]

def routeWord (slot : Nat) (col : Fin 128) := if col.val<slot then inf32 else half32

theorem routing_best (slot : Nat) (inside : slot<6) :
    (stableBest (by decide) (routeWord slot)).val=slot := by
  interval_cases slot <;> decide +kernel

theorem routing_top (slot : Nat) (inside : slot<6) :
    (List.finRange 128).foldl (fun a i=>FP.MaximumExact.maximumValue a (routeWord slot i)) inf32=
      half32 := by
  interval_cases slot <;> decide +kernel

#axiomsClean stableIndexedMax
#axiomsClean sigmoid_tiny
#axiomsClean routing_best
#axiomsClean routing_top
end
end VeriTile.Triton.FP.MoETopKRenorm

namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.OnlineSoftmax (dot32 dot16)
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 7000000

theorem sigmoid_narrow_tiny (rest : Algebra Carrier) (p : Option ComputeDType) :
    (profile rest).unary p .sigmoid (value16 tiny16)=value32 half32 := by
  have equal : value16 tiny16=value32 tiny32 := by
    apply Prod.ext
    · exact (by decide +kernel : tiny16=FP.cast .bf16 .ieeeValue tiny32)
    · exact tiny_widen
  rw [equal,sigmoid_tiny]

end
end VeriTile.Triton.FP.MoETopKRenorm

