import bench.bug_detection.tasks.ben_bias_addmm.Proofs.FP.Words
import bench.support.FP.Lemmas.BiasAddmm.Numerics
set_option autoImplicit false
namespace VeriTile.Bench.BugDetection.ben_bias_addmm.SourceGraph
open VeriTile.Bench.Lemmas.BiasAddmm VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

theorem base_widen (rest : Algebra Carrier) (x : Carrier) :
    (base rest).cast (some .fp32) .bf16 .fp32 x=value32 (FP.cast .fp32 .ieeeValue x.1) := rfl
theorem base_add (rest : Algebra Carrier) (a b : Carrier) :
    (base rest).binary (some .fp32) .fp32 .add a b=value32 (FP.add .ieeeValue a.2 b.2) := rfl
theorem base_mul (rest : Algebra Carrier) (a b : Carrier) :
    (base rest).binary (some .fp32) .fp32 .mul a b=value32 (FP.mul .ieeeValue a.2 b.2) := rfl
def productAt (rest : Algebra Carrier) (k : Fin 2048) : Carrier :=
  (base rest).binary (some .fp32) .fp32 .mul
    ((base rest).cast (some .fp32) .bf16 .fp32 (value16 (if k.val=0 then xWord else FP.Value.zero .bf16)))
    ((base rest).cast (some .fp32) .bf16 .fp32 (value16 (if k.val=0 then wWord else FP.Value.zero .bf16)))

theorem product_at (rest : Algebra Carrier) (k : Fin 2048) : productAt rest k=value32 (term k) := by
  change value32 (FP.mul .ieeeValue
    (FP.cast .fp32 .ieeeValue (if k.val=0 then xWord else FP.Value.zero .bf16))
    (FP.cast .fp32 .ieeeValue (if k.val=0 then wWord else FP.Value.zero .bf16)))=value32 (term k)
  by_cases h : k.val=0
  · simp only [term,h,↓reduceIte]
    exact congrArg value32 product_exact
  · simp only [term,h,↓reduceIte]
    exact congrArg value32 zero_product

theorem fold_words (rest : Algebra Carrier) (xs : List (Fin 2048)) (seed : FP.Value .fp32) :
    xs.foldl (fun a k=>(base rest).binary (some .fp32) .fp32 .add a (productAt rest k)) (value32 seed)=
      value32 (xs.foldl (fun a k=>FP.add .ieeeValue a (term k)) seed) := by
  induction xs generalizing seed with
  | nil => rfl
  | cons k xs ih =>
    rw [List.foldl_cons,List.foldl_cons]
    have step : (base rest).binary (some .fp32) .fp32 .add (value32 seed) (productAt rest k)=
        value32 (FP.add .ieeeValue seed (term k)) := by
      rw [product_at,base_add]
      rfl
    rw [step]
    exact ih _

theorem ordered_dot (rest : Algebra Carrier) {rows cols : Nat}
    (a : Values Carrier .bf16 [rows,2048]) (b : Values Carrier .bf16 [2048,cols])
    (row : Fin rows) (col : Fin cols)
    (left : ∀ k,a (row,k,PUnit.unit)=value16 (if k.val=0 then xWord else FP.Value.zero .bf16))
    (right : ∀ k,b (k,col,PUnit.unit)=value16 (if k.val=0 then wWord else FP.Value.zero .bf16)) :
    VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values (base rest)
      .bf16 .bf16 [] a b (row,col,PUnit.unit)=value32 productWord := by
  simp only [VeriTile.Bench.Lemmas.RouterCast.SourceGraph.Graph.values,toFloat,left,right,base_zero]
  change (List.finRange 2048).foldl
    (fun a k=>(base rest).binary (some .fp32) .fp32 .add a (productAt rest k))
    (value32 (FP.Value.zero .fp32))=value32 productWord
  rw [fold_words]
  exact congrArg value32 accumulate_zero

theorem acc_base_add (rest : Algebra Carrier) (a b : Carrier) :
    (VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.model rest).binary
      (some .fp32) .fp32 .add a b=(base rest).binary (some .fp32) .fp32 .add a b := rfl
theorem acc_base_mul (rest : Algebra Carrier) (a b : Carrier) :
    (VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.model rest).binary
      (some .fp32) .fp32 .mul a b=(base rest).binary (some .fp32) .fp32 .mul a b := rfl
theorem acc_base_widen (rest : Algebra Carrier) (a : Carrier) :
    (VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.model rest).cast
      (some .fp32) .bf16 .fp32 a=(base rest).cast (some .fp32) .bf16 .fp32 a := rfl

theorem ordered_acc_dot (rest : Algebra Carrier) {rows cols : Nat}
    (a : Values Carrier .bf16 [rows,2048]) (b : Values Carrier .bf16 [2048,cols])
    (c : Values Carrier .real [rows,cols]) (row : Fin rows) (col : Fin cols)
    (left : ∀ k,a (row,k,PUnit.unit)=value16 (if k.val=0 then xWord else FP.Value.zero .bf16))
    (right : ∀ k,b (k,col,PUnit.unit)=value16 (if k.val=0 then wWord else FP.Value.zero .bf16))
    (seed : c (row,col,PUnit.unit)=value32 (FP.cast .fp32 .ieeeValue biasWord)) :
    accValues (VeriTile.Bench.Lemmas.Muon.SourceGraph.Graph.model rest) [] a b c
      (row,col,PUnit.unit)=value32 biasedWord := by
  simp only [accValues,left,right,seed,acc_base_add,acc_base_mul,acc_base_widen]
  change (List.finRange 2048).foldl
    (fun a k=>(base rest).binary (some .fp32) .fp32 .add a (productAt rest k))
    (value32 (FP.cast .fp32 .ieeeValue biasWord))=value32 biasedWord
  rw [fold_words]
  exact congrArg value32 accumulate_bias
#axiomsClean base_widen
#axiomsClean base_add
#axiomsClean base_mul
#axiomsClean product_at
#axiomsClean fold_words
#axiomsClean ordered_dot
#axiomsClean ordered_acc_dot
end
end VeriTile.Bench.BugDetection.ben_bias_addmm.SourceGraph

