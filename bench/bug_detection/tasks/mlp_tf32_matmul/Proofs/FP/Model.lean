import bench.support.FP.Lemmas.BiasAddmm.Model
namespace VeriTile.Bench.BugDetection.mlp_tf32_matmul.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 3000000
abbrev Carrier := VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.Carrier
abbrev value32 := VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.value32

/-- Explicit rounded-operand software profile: preserve nonfinite FP32 words;
round finite magnitudes to ten fraction bits, nearest with even ties. The result
remains an FP32 word. This selected interpretation asserts no native backend
conformance. -/
def quantize (x : FP.Value .fp32) : FP.Value .fp32 :=
  if x.bits.toNat/2^23%256=255 then x else
    let high := x.bits.toNat/8192
    let low := x.bits.toNat%8192
    let rounded := if 4096<low ∨ (low=4096 ∧ high%2=1) then high+1 else high
    FP.Value.ofBits .fp32 (rounded*8192)

def operand (rounded : Bool) (x : FP.Value .fp32) := if rounded then quantize x else x

/-- All ordered FP32 products and additions are retained. Only the actual
input_precision option chooses whether each FP32 operand is quantized. -/
def values (rounded : Bool) : (batch : TileShape) → {m k n : Nat} →
    Values Carrier .real (batch++[m,k]) → Values Carrier .real (batch++[k,n]) →
    Values Carrier .real (batch++[m,n])
  | [],_,k,_,a,b => fun (row,col,_)=>value32
      ((List.finRange k).foldl (fun acc t=>FP.add .ieeeValue acc
        (FP.mul .ieeeValue (operand rounded (a (row,t,PUnit.unit)).2)
          (operand rounded (b (t,col,PUnit.unit)).2))) (FP.Value.zero .fp32))
  | _::rest,_,_,_,a,b => fun (head,tail)=>values rounded rest (fun i=>a (head,i)) (fun i=>b (head,i)) tail

def model (rest : Algebra Carrier) : Algebra Carrier :=
  let base := VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph.model rest
  {base with dotWithOptions := fun p options {batch} {m} {k} {n} a b=>
    if options={inputPrecision:=some "ieee"} then some (values Bool.false batch a b)
    else if options={inputPrecision:=some "tf32"} then some (values Bool.true batch a b)
    else base.dotWithOptions p options a b}

theorem ieee_supported (rest : Algebra Carrier) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Carrier .real [m,k]) (b : Values Carrier .real [k,n]) :
    (model rest).dotWithOptions p {inputPrecision:=some "ieee"} (batch:=[]) a b=
      some (values Bool.false [] a b) := by simp [model]
theorem tf32_supported (rest : Algebra Carrier) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Carrier .real [m,k]) (b : Values Carrier .real [k,n]) :
    (model rest).dotWithOptions p {inputPrecision:=some "tf32"} (batch:=[]) a b=
      some (values Bool.true [] a b) := by simp [model]

theorem cast_same (rest : Algebra Carrier) (p : Option ComputeDType) (d : FloatDType) (a : Carrier) :
    (model rest).cast p d d a=a :=
  VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.cast_same rest p d a

#axiomsClean cast_same
#axiomsClean ieee_supported
#axiomsClean tf32_supported
end
end VeriTile.Bench.BugDetection.mlp_tf32_matmul.SourceGraph
