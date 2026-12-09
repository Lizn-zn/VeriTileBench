import VeriTile.Triton.DSL
import bench.support.FP.DenseTile
import bench.support.FP.Lemmas.ColumnLocalDot.ColumnLocalDot
import VeriTile.Triton.Float.PrecisionIdentityLaws
import VeriTile.Triton.Float.ScalarOpsLaws
import VeriTile.Triton.Float.CountConversionExact
import Mathlib.Tactic.FinCases
import VeriTile.Meta.Disprove
import bench.support.FP.PortTable
import VeriTile.Triton.Float.ProgramEquivalenceSyntax
import VeriTile.Triton.Float.GuardedIO

namespace VeriTile.Bench.Lemmas.EmbeddingOneHot.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 5000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false
set_option linter.unusedSimpArgs false

abbrev Carrier := FP.PrecisionIdentityLaws.CastValue
abbrev one16 := FP.ScalarOpsLaws.one .bf16
abbrev one32 := FP.ScalarOpsLaws.one .fp32
abbrev zero16 := FP.Value.zero .bf16
abbrev zero32 := FP.Value.zero .fp32
abbrev nan16 := FP.Value.qNaN .bf16
abbrev nan32 := FP.Value.qNaN .fp32

/-- Storage has actual BF16 words, and FP32 arithmetic has actual FP32 words. -/
def asFP32 : Carrier → FP.Value .fp32
  | .inl x => FP.cast .fp32 .ieeeValue x
  | .inr x => x

/-- Stable maximum with first-index ties and first-NaN propagation. -/
def best {n : Nat} (nonempty : 0<n) (values : Fin n → FP.Value .fp32) : Fin n :=
  (List.finRange n).foldl (fun selected candidate =>
    if (values selected).isNaN then selected
    else if (values candidate).isNaN then candidate
    else if FP.lt .ieeeValue (values selected) (values candidate) then candidate else selected) ⟨0,nonempty⟩

def maxima (dtype : FloatDType) {shape : TileShape} (ax : Fin shape.length)
    (values : Values Carrier dtype.toTileDType shape) :
    Option (Values Carrier dtype.toTileDType (TileShape.eraseAxis shape ax) ×
      Values Carrier .nat (TileShape.eraseAxis shape ax)) :=
  if nonempty : 0<TileShape.axisDim shape ax then
    let index := fun out => best nonempty (fun k => asFP32 (toFloat dtype (values (TileShape.insertAxisIndex shape ax out k))))
    some (fun out => values (TileShape.insertAxisIndex shape ax out (index out)),fun out => (index out).val)
  else none

/-- All floating primitives used by this source are explicit word operations.
The rest supplies only unused operations and malformed-format carrier cases. -/
def scalar (rest : Algebra Carrier) : Algebra Carrier := by
  classical
  exact {rest with
    literal := fun _ dtype value =>
      if value=0 then if dtype=.bf16 then .inl zero16 else .inr zero32
      else if value=1 then if dtype=.bf16 then .inl one16 else .inr one32
      else rest.literal none dtype value
    cast := fun p src dst value =>
      if src=dst then value else match src,dst,value with
      | .bf16,.fp32,.inl x | .bf16,.real,.inl x => .inr (FP.cast .fp32 .ieeeValue x)
      | .fp32,.bf16,.inr x | .real,.bf16,.inr x => .inl (FP.cast .bf16 .ieeeValue x)
      | _,_,_ => rest.cast p src dst value
    binary := fun p dtype operation left right =>
      match dtype,operation,left,right with
      | .fp32,.add,.inr x,.inr y | .real,.add,.inr x,.inr y => .inr (FP.add .ieeeValue x y)
      | .fp32,.mul,.inr x,.inr y | .real,.mul,.inr x,.inr y => .inr (FP.mul .ieeeValue x y)
      | _,_,_,_ => rest.binary p dtype operation left right
    indexedMax := fun p dtype {shape} ax values =>
      if dtype=.bf16 ∨ dtype=.real ∨ dtype=.fp32 then maxima dtype ax values else rest.indexedMax p dtype ax values }

def model (rest : Algebra Carrier) : Algebra Carrier :=
  VeriTile.Bench.Lemmas.ColumnLocalDot.model (scalar rest)

theorem indexed_supported (rest : Algebra Carrier) (p : Option ComputeDType) {shape : TileShape}
    (ax : Fin shape.length) (values : Values Carrier .bf16 shape) :
    (model rest).indexedMax p .bf16 ax values = maxima .bf16 ax values := by
  simp [model,VeriTile.Bench.Lemmas.ColumnLocalDot.model,scalar]

theorem indexed_supported_real (rest : Algebra Carrier) (p : Option ComputeDType) {shape : TileShape}
    (ax : Fin shape.length) (values : Values Carrier .real shape) :
    (model rest).indexedMax p .real ax values = maxima .real ax values := by
  simp [model,VeriTile.Bench.Lemmas.ColumnLocalDot.model,scalar]

theorem dot_supported (rest : Algebra Carrier) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Carrier .bf16 [m,k]) (b : Values Carrier .bf16 [k,n]) :
    (model rest).dotTyped p .bf16 .bf16 .fp32 {} (batch := []) a b =
      some (VeriTile.Bench.Lemmas.ColumnLocalDot.values (scalar rest)
        (some .fp32) .bf16 .bf16 .fp32 [] a b) :=
  VeriTile.Bench.Lemmas.ColumnLocalDot.supported (scalar rest) p (batch := []) (m := m) (k := k) (n := n) a b

theorem maxima_nonempty (dtype : FloatDType) {shape : TileShape} (ax : Fin shape.length)
    (nonempty : 0<TileShape.axisDim shape ax) (values : Values Carrier dtype.toTileDType shape) :
    maxima dtype ax values = some (
      fun out => values (TileShape.insertAxisIndex shape ax out
        (best nonempty (fun k => asFP32 (toFloat dtype (values (TileShape.insertAxisIndex shape ax out k)))))),
      fun out => (best nonempty (fun k => asFP32 (toFloat dtype (values (TileShape.insertAxisIndex shape ax out k))))).val) := by
  simp [maxima,nonempty]

@[simp] theorem widen_zero : FP.cast .fp32 .ieeeValue zero16 = zero32 := by kernel_decide
@[simp] theorem widen_nan : FP.cast .fp32 .ieeeValue nan16 = nan32 := by kernel_decide
@[simp] theorem narrow_nan : FP.cast .bf16 .ieeeValue nan32 = nan16 := by kernel_decide
@[simp] theorem narrow_zero : FP.cast .bf16 .ieeeValue zero32 = zero16 := by kernel_decide

theorem widen_one : FP.cast .fp32 .ieeeValue one16 = one32 := by
  rw [FP.CastExact.cast_widen_of_decode_finite one16 Bool.false 1 (FP.ScalarOpsLaws.one_decode .bf16)]
  kernel_decide

theorem narrow_one : FP.cast .bf16 .ieeeValue one32 = one16 := by
  have h := FP.CastExact.bf16_widen_return_of_decode_finite one16 Bool.false 1 (FP.ScalarOpsLaws.one_decode .bf16)
  rw [widen_one] at h
  exact h

theorem best_zero {n : Nat} (nonempty : 0<n) (values : Fin n → FP.Value .fp32)
    (zero : ∀ k, values k=zero32) : (best nonempty values).val=0 := by
  have h (xs : List (Fin n)) (initial : Fin n) :
      xs.foldl (fun selected candidate =>
        if (values selected).isNaN then selected else if (values candidate).isNaN then candidate
        else if FP.lt .ieeeValue (values selected) (values candidate) then candidate else selected) initial = initial := by
    induction xs generalizing initial with
    | nil => rfl
    | cons k xs ih =>
      simp only [List.foldl_cons,zero]
      have nan : zero32.isNaN=Bool.false := by kernel_decide
      have lt : FP.lt .ieeeValue zero32 zero32=Bool.false := by kernel_decide
      simpa only [zero,nan,lt,Bool.false_eq_true,↓reduceIte] using ih initial
  exact congrArg Fin.val (h (List.finRange n) ⟨0,nonempty⟩)

#axiomsClean indexed_supported
#axiomsClean indexed_supported_real
#axiomsClean dot_supported
#axiomsClean maxima_nonempty
#axiomsClean widen_zero
#axiomsClean widen_nan
#axiomsClean narrow_nan
#axiomsClean narrow_zero
#axiomsClean widen_one
#axiomsClean narrow_one
#axiomsClean best_zero
@[simp] theorem scalar_zero (rest : Algebra Carrier) (p : Option ComputeDType) :
    (scalar rest).literal p .fp32 0 = .inr zero32 := by simp [scalar]
@[simp] theorem scalar_cast_widen (rest : Algebra Carrier) (p : Option ComputeDType) (x : FP.Value .bf16) :
    (scalar rest).cast p .bf16 .fp32 (.inl x) = .inr (FP.cast .fp32 .ieeeValue x) := by simp [scalar]
@[simp] theorem scalar_add (rest : Algebra Carrier) (p : Option ComputeDType) (x y : FP.Value .fp32) :
    (scalar rest).binary p .fp32 .add (.inr x) (.inr y) = .inr (FP.add .ieeeValue x y) := rfl
@[simp] theorem scalar_mul (rest : Algebra Carrier) (p : Option ComputeDType) (x y : FP.Value .fp32) :
    (scalar rest).binary p .fp32 .mul (.inr x) (.inr y) = .inr (FP.mul .ieeeValue x y) := rfl

theorem one_finite : one32.toRat?.isSome = Bool.true := by kernel_decide

theorem mul_one_one : FP.mul .ieeeValue one32 one32 = one32 := by
  rw [FP.ScalarOpsLaws.mul_one_cast]
  exact FP.CastExact.cast_same_of_finite one32 one_finite

theorem add_zero_one : FP.add .ieeeValue zero32 one32 = one32 := by
  rw [FP.CountConversion.Exact.add_of_nonnegative_decodes zero32 one32 0 1
    (by kernel_decide) (FP.ScalarOpsLaws.one_decode .fp32)]
  simpa only [zero_add] using FP.CountConversion.Exact.fromNat_one

theorem mul_zero_nan : FP.mul .ieeeValue zero32 nan32 = nan32 := by kernel_decide

theorem add_nan (x : FP.Value .fp32) : FP.add .ieeeValue nan32 x = nan32 := by
  have decoded : nan32.decode = .nan Bool.false Bool.false (2^22) := by kernel_decide
  cases h : x.decode <;>
    simp only [FP.add,FP.prepare,FP.Config.ieeeValue,Bool.false_and,Bool.false_eq_true,↓reduceIte,decoded,h]

theorem add_one_nan : FP.add .ieeeValue one32 nan32 = nan32 := by
  rw [FP.ScalarOpsLaws.add_comm]
  exact add_nan one32

/-- Exact ordered software dot for a one-hot row whose unselected second
weight is NaN. The zero coefficient still participates in the dot. -/
theorem dot_has_nan (rest : Algebra Carrier) {rows cols : Nat}
    (a : Values Carrier .bf16 [rows,1024]) (b : Values Carrier .bf16 [1024,cols])
    (row : Fin rows) (col : Fin cols)
    (oneHot : ∀ k, a (row,k,PUnit.unit) = .inl (if k.val=0 then one16 else zero16))
    (weights : ∀ k, b (k,col,PUnit.unit) = .inl (if k.val=0 then one16 else if k.val=1 then nan16 else zero16)) :
    VeriTile.Bench.Lemmas.ColumnLocalDot.values (scalar rest) (some .fp32)
      .bf16 .bf16 .fp32 [] a b (row,col,PUnit.unit) = .inr nan32 := by
  simp only [VeriTile.Bench.Lemmas.ColumnLocalDot.values,ofFloat,toFloat,
    oneHot,weights,scalar_zero,scalar_cast_widen,scalar_mul,scalar_add]
  let step := fun (acc : Carrier) (k : Fin 1024) =>
    (scalar rest).binary (some .fp32) .fp32 .add acc
      (.inr (FP.mul .ieeeValue
        (FP.cast .fp32 .ieeeValue (if k.val=0 then one16 else zero16))
        (FP.cast .fp32 .ieeeValue (if k.val=0 then one16 else if k.val=1 then nan16 else zero16))))
  change (List.finRange 1024).foldl step (.inr zero32) = .inr nan32
  have absorbing (xs : List (Fin 1024)) : xs.foldl step (.inr nan32) = .inr nan32 := by
    induction xs with
    | nil => rfl
    | cons k xs ih =>
      rw [List.foldl_cons]
      have h : step (.inr nan32) k = .inr nan32 := by simp only [step,scalar_add,add_nan]
      rw [h]
      exact ih
  rw [List.finRange_succ_eq_map 1023,List.finRange_succ_eq_map 1022,List.map_cons,
    List.foldl_cons,List.foldl_cons]
  have first : step (.inr zero32) (0 : Fin 1024) = .inr one32 := by
    simp [step,scalar_add,widen_one,mul_one_one,add_zero_one]
  have second : step (.inr one32) (Fin.succ (0 : Fin 1023)) = .inr nan32 := by
    simp [step,scalar_add,widen_one,mul_zero_nan,add_one_nan]
  rw [first,second]
  exact absorbing _

#axiomsClean scalar_zero
#axiomsClean scalar_cast_widen
#axiomsClean scalar_add
#axiomsClean scalar_mul
#axiomsClean one_finite
#axiomsClean mul_one_one
#axiomsClean add_zero_one
#axiomsClean mul_zero_nan
#axiomsClean add_nan
#axiomsClean add_one_nan
#axiomsClean dot_has_nan
def originalSource (n : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(n))
    j = tl.arange($(1024))
    h = tl.arange($(2048))
    x = tl.load($(x_ptr) + r[:, None] * $(1024) + j[None, :], dtype=tl.bfloat16)
    index = tl.argmax(x, axis=1)
    y = tl.load($(weight_ptr) + index[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(2048) + h[None, :], y)
  }

def originalExecution (rest : Algebra Carrier) (n : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (originalSource n).surfaceBody initial = some final} := by
  refine ⟨?_, ?_⟩
  swap
  simp [originalSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,indexed_supported,indexed_supported_real,
    maxima,TileShape.axisDim]
  rfl

#axiomsClean originalExecution

def candidateSource (n : Nat) : ComputeKernel :=
  let x_ptr : RegionName := "x"
  let weight_ptr : RegionName := "weight"
  let out_ptr : RegionName := "out"
  triton {
    r = tl.arange($(n))
    j = tl.arange($(1024))
    h = tl.arange($(2048))
    x = tl.load($(x_ptr) + r[:, None] * $(1024) + j[None, :], dtype=tl.bfloat16)
    index = tl.argmax(x, axis=1)
    indicator = tl.where(j[None, :] == index[:, None], 1.0, 0.0).to(tl.bfloat16)
    w = tl.load($(weight_ptr) + j[:, None] * $(2048) + h[None, :], dtype=tl.bfloat16)
    y = tl.dot(indicator, w).to(tl.bfloat16)
    tl.store($(out_ptr) + r[:, None] * $(2048) + h[None, :], y)
  }

def candidateExecution (rest : Algebra Carrier) (n : Nat) (initial : State Carrier) :
    {final : State Carrier // run (model rest) (candidateSource n).surfaceBody initial = some final} := by
  refine ⟨?_, ?_⟩
  swap
  simp [candidateSource,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,indexed_supported,indexed_supported_real,
    maxima,TileShape.axisDim,dot_supported]
  rfl

#axiomsClean candidateExecution

def argIndex (rest : Algebra Carrier) (n : Nat) (initial : State Carrier) (row : Fin n) : Fin 1024 :=
  best (by decide) (fun k => asFP32 ((model rest).cast (some .fp32) .bf16 .real
    (Cell.read .bf16 (initial.mem "x" (row.val*1024+k.val)))))

def indicator (rest : Algebra Carrier) (n : Nat) (initial : State Carrier) : Values Carrier .bf16 [n,1024] :=
  fun (row,k,_) => (model rest).cast none .real .bf16
    (if k.val=(argIndex rest n initial row).val
      then (model rest).literal (some .fp32) .real 1 else (model rest).literal (some .fp32) .real 0)

def weights (initial : State Carrier) : Values Carrier .bf16 [1024,2048] :=
  fun (k,col,_) => Cell.read .bf16 (initial.mem "weight" (k.val*2048+col.val))

theorem original_at_zero (rest : Algebra Carrier) (n : Nat) (positive : 0<n) (initial : State Carrier) :
    (originalExecution rest n initial).val.mem "out" 0 = Cell.mk .bf16
      (Cell.read .bf16 (initial.mem "weight" ((argIndex rest n initial ⟨0,positive⟩).val*2048))) := by
  simp only [originalExecution]
  rw [FP.DenseTile.matrix_at_explicit n 2048 "out" _ _ 0 (by omega)]
  simp only [FP.DenseTile.matrixIndex,argIndex,TileShape.insertAxisIndex,ofFloat,toFloat,
    Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero]
  rfl

theorem candidate_at_zero (rest : Algebra Carrier) (n : Nat) (positive : 0<n) (initial : State Carrier) :
    (candidateExecution rest n initial).val.mem "out" 0 = Cell.mk .bf16
      ((model rest).cast none .fp32 .bf16
        (VeriTile.Bench.Lemmas.ColumnLocalDot.values (scalar rest) (some .fp32)
          .bf16 .bf16 .fp32 [] (indicator rest n initial) (weights initial)
          ((⟨0,positive⟩ : Fin n),(⟨0,by decide⟩ : Fin 2048),PUnit.unit))) := by
  simp only [candidateExecution]
  rw [FP.DenseTile.matrix_at_explicit n 2048 "out" _ _ 0 (by omega)]
  simp only [FP.DenseTile.matrixIndex,argIndex,indicator,weights,TileShape.insertAxisIndex,ofFloat,toFloat,
    Nat.zero_div,Nat.zero_mod,Nat.zero_mul,Nat.zero_add,Nat.add_zero,integralMod,numericEq,bop,
    Broadcast.leftIndex,Broadcast.rightIndex,decide_eq_true_eq]
  simp only [id_eq, show (1.0 : ℝ)=1 by norm_num, show (0.0 : ℝ)=0 by norm_num]
  conv_rhs => unfold indicator weights argIndex

#axiomsClean original_at_zero
#axiomsClean candidate_at_zero
end
end VeriTile.Bench.Lemmas.EmbeddingOneHot.SourceGraph

namespace VeriTile.Bench.Lemmas.EmbeddingOneHot.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 5000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false
set_option linter.unusedSimpArgs false

@[simp] theorem model_widen (rest : Algebra Carrier) (p : Option ComputeDType) (x : FP.Value .bf16) :
    (model rest).cast p .bf16 .real (.inl x) = .inr (FP.cast .fp32 .ieeeValue x) := rfl

@[simp] theorem model_narrow (rest : Algebra Carrier) (p : Option ComputeDType) (x : FP.Value .fp32) :
    (model rest).cast p .real .bf16 (.inr x) = .inl (FP.cast .bf16 .ieeeValue x) := rfl

@[simp] theorem model_narrow_fp32 (rest : Algebra Carrier) (p : Option ComputeDType) (x : FP.Value .fp32) :
    (model rest).cast p .fp32 .bf16 (.inr x) = .inl (FP.cast .bf16 .ieeeValue x) := rfl

@[simp] theorem model_literal_zero (rest : Algebra Carrier) (p : Option ComputeDType) :
    (model rest).literal p .real 0 = .inr zero32 := by
  simp [model,VeriTile.Bench.Lemmas.ColumnLocalDot.model,scalar]

@[simp] theorem model_literal_one (rest : Algebra Carrier) (p : Option ComputeDType) :
    (model rest).literal p .real 1 = .inr one32 := by
  simp [model,VeriTile.Bench.Lemmas.ColumnLocalDot.model,scalar]

theorem argIndex_zero (rest : Algebra Carrier) (n : Nat) (initial : State Carrier) (row : Fin n)
    (pattern : ∀ k : Fin 1024, Cell.read .bf16 (initial.mem "x" (row.val*1024+k.val)) = .inl zero16) :
    (argIndex rest n initial row).val=0 := by
  apply best_zero
  intro k
  simp only [pattern,model_widen,widen_zero,asFP32]

theorem indicator_zero (rest : Algebra Carrier) (n : Nat) (initial : State Carrier) (row : Fin n)
    (pattern : ∀ k : Fin 1024, Cell.read .bf16 (initial.mem "x" (row.val*1024+k.val)) = .inl zero16)
    (k : Fin 1024) : indicator rest n initial (row,k,PUnit.unit) = .inl (if k.val=0 then one16 else zero16) := by
  simp only [indicator,argIndex_zero rest n initial row pattern]
  split_ifs <;> simp only [model_literal_zero,model_literal_one,model_narrow,narrow_one,narrow_zero]

def weightValue (offset : Nat) : Carrier :=
  .inl (if offset=0 then one16 else if offset=2048 then nan16 else zero16)

theorem weight_column (initial : State Carrier)
    (pattern : ∀ k, Cell.read .bf16 (initial.mem "weight" k) = weightValue k)
    (k : Fin 1024) : weights initial (k,(⟨0,by decide⟩ : Fin 2048),PUnit.unit) =
      .inl (if k.val=0 then one16 else if k.val=1 then nan16 else zero16) := by
  simp only [weights,Nat.add_zero,pattern,weightValue]
  have first : k.val*2048=0 ↔ k.val=0 := by omega
  have second : k.val*2048=2048 ↔ k.val=1 := by omega
  simp only [first,second]

theorem original_output (rest : Algebra Carrier) (n : Nat) (positive : 0<n) (initial : State Carrier)
    (zero : ∀ k, Cell.read .bf16 (initial.mem "x" k) = .inl zero16)
    (weight : ∀ k, Cell.read .bf16 (initial.mem "weight" k) = weightValue k) :
    (originalExecution rest n initial).val.mem "out" 0 = Cell.mk .bf16 (.inl one16 : Carrier) := by
  rw [original_at_zero rest n positive initial]
  have index := argIndex_zero rest n initial (⟨0,positive⟩ : Fin n) (fun _ => zero _)
  rw [index]
  simp only [Nat.zero_mul,weight,weightValue,↓reduceIte]

theorem candidate_output (rest : Algebra Carrier) (n : Nat) (positive : 0<n) (initial : State Carrier)
    (zero : ∀ k, Cell.read .bf16 (initial.mem "x" k) = .inl zero16)
    (weight : ∀ k, Cell.read .bf16 (initial.mem "weight" k) = weightValue k) :
    (candidateExecution rest n initial).val.mem "out" 0 = Cell.mk .bf16 (.inl nan16 : Carrier) := by
  rw [candidate_at_zero rest n positive initial]
  have nan := dot_has_nan rest (indicator rest n initial) (weights initial)
    (⟨0,positive⟩ : Fin n) (⟨0,by decide⟩ : Fin 2048)
    (indicator_zero rest n initial _ (fun _ => zero _)) (weight_column initial weight)
  rw [nan]
  simp only [model_narrow_fp32,narrow_nan]

theorem output_distinct : Cell.mk .bf16 (.inl one16 : Carrier) ≠ Cell.mk .bf16 (.inl nan16 : Carrier) := by
  intro equal
  have words := congrArg (fun c => Cell.read .bf16 c) equal
  simp only [Cell.read_same] at words
  have bits := congrArg (fun c : Carrier => match c with | .inl x => x.bits.toNat | .inr _ => 0) words
  have different : one16.bits.toNat ≠ nan16.bits.toNat := by kernel_decide
  exact different bits

#axiomsClean model_widen
#axiomsClean model_narrow
#axiomsClean model_narrow_fp32
#axiomsClean model_literal_zero
#axiomsClean model_literal_one
#axiomsClean argIndex_zero
#axiomsClean indicator_zero
#axiomsClean weight_column
#axiomsClean original_output
#axiomsClean candidate_output
#axiomsClean output_distinct
end
end VeriTile.Bench.Lemmas.EmbeddingOneHot.SourceGraph

namespace VeriTile.Bench.Lemmas.EmbeddingOneHot.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 5000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false
set_option linter.unusedSimpArgs false

theorem original_safe (rest : Algebra Carrier) (n : Nat) (bounded : n ≤ 64)
    (bounds : RegionName → Nat) (hx : 65536 ≤ bounds "x") (hw : 2097152 ≤ bounds "weight")
    (ho : n*2048 ≤ bounds "out") (initial : State Carrier) :
    Safety.traceSafeList (model rest) bounds (originalSource n).surfaceBody initial := by
  simp [originalSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod,
    indexed_supported_real,maxima,TileShape.axisDim]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,State.scatter_regs]
  refine ⟨?_,?_,?_⟩
  · intro row k
    change row.val*1024+k.val < bounds "x"
    have hr := row.isLt
    have hk := k.isLt
    omega
  · intro row col
    change (argIndex rest n initial row).val*2048+col.val < bounds "weight"
    have selected := (argIndex rest n initial row).isLt
    have hc := col.isLt
    omega
  · intro row col
    change row.val*2048+col.val < bounds "out"
    have hr := row.isLt
    have hc := col.isLt
    omega

theorem candidate_safe (rest : Algebra Carrier) (n : Nat) (bounded : n ≤ 64)
    (bounds : RegionName → Nat) (hx : 65536 ≤ bounds "x") (hw : 2097152 ≤ bounds "weight")
    (ho : n*2048 ≤ bounds "out") (initial : State Carrier) :
    Safety.traceSafeList (model rest) bounds (candidateSource n).surfaceBody initial := by
  simp [candidateSource,ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,
    Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,Safety.safeMask,
    Safety.addressSafe,Safety.maskActive,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,integralMod,
    indexed_supported_real,maxima,TileShape.axisDim,dot_supported]
  try simp only [Safety.safeOp.eq_def]
  try simp [Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    evalOp_unfold,State.setReg,numeric,natLt,natLe,numericEq,bop,Region.cast,Option.bind,
    Broadcast.leftIndex,Broadcast.rightIndex,integralMod,State.scatter_regs]
  refine ⟨?_,?_,?_⟩
  · intro row k
    change row.val*1024+k.val < bounds "x"
    have hr := row.isLt
    have hk := k.isLt
    omega
  · intro k col
    change k.val*2048+col.val < bounds "weight"
    have hk := k.isLt
    have hc := col.isLt
    omega
  · intro row col
    change row.val*2048+col.val < bounds "out"
    have hr := row.isLt
    have hc := col.isLt
    omega

#axiomsClean original_safe
#axiomsClean candidate_safe
end
end VeriTile.Bench.Lemmas.EmbeddingOneHot.SourceGraph

namespace VeriTile.Bench.Lemmas.EmbeddingOneHot.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 5000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false
set_option linter.unusedSimpArgs false

def source (candidate : Bool) : ComputeKernel := if candidate then candidateSource 64 else originalSource 64

def io (α : Type) : ProgramIO α α where
  inputs := [⟨.bf16,[65536],"x"⟩,⟨.bf16,[2097152],"weight"⟩]
  outputs := [⟨.bf16,[131072],"out"⟩]
  scratch := []
  buffers := ["x","weight","out"]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ _ => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ _ => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ _ => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

def witnessVals : (io Carrier).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))
  · exact fun _ => .inl zero16
  · exact fun j => weightValue j.1.val

def witnessState : State Carrier where
  mem := fun region offset => Cell.mk .bf16 (if region="weight" then weightValue offset else .inl zero16)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def witnessBounds (region : RegionName) : Nat := if region ∈ (io Carrier).buffers then 2097152 else 0

theorem witness_in_bounds : (io Carrier).InBounds witnessBounds witnessVals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro region outside
    simp only [witnessBounds,if_neg outside]
  · intro i j active
    fin_cases i
    · change TileIndex [65536] at j
      change TileShape.linearIndex [65536] j < witnessBounds "x"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero]
      have bound : witnessBounds "x"=2097152 := by simp [witnessBounds,io]
      rw [bound]
      have hi := j.1.isLt
      omega
    · change TileIndex [2097152] at j
      change TileShape.linearIndex [2097152] j < witnessBounds "weight"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero]
      simpa [witnessBounds,io] using j.1.isLt
  · intro o j active
    fin_cases o
    change TileIndex [131072] at j
    change TileShape.linearIndex [131072] j < witnessBounds "out"
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero]
    have bound : witnessBounds "out"=2097152 := by simp [witnessBounds,io]
    rw [bound]
    have hi := j.1.isLt
    omega
  · intro k j active
    fin_cases k

theorem witness_input_cells : (io Carrier).InputCells witnessVals witnessState := by
  intro i j active
  fin_cases i
  · change TileIndex [65536] at j
    change Cell.mk .bf16 (.inl zero16 : Carrier) = Cell.mk .bf16 (.inl zero16 : Carrier)
    rfl
  · change TileIndex [2097152] at j
    change Cell.mk .bf16 (weightValue (TileShape.linearIndex [2097152] j)) = Cell.mk .bf16 (weightValue j.1.val)
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero]

theorem original_output_of_run (rest : Algebra Carrier) (initial final : State Carrier)
    (executed : run (model rest) (originalSource 64).surfaceBody initial = some final)
    (zero : ∀ k, Cell.read .bf16 (initial.mem "x" k) = .inl zero16)
    (weight : ∀ k, Cell.read .bf16 (initial.mem "weight" k) = weightValue k) :
    final.mem "out" 0 = Cell.mk .bf16 (.inl one16 : Carrier) := by
  have same := Option.some.inj ((originalExecution rest 64 initial).property.symm.trans executed)
  rw [←same]
  exact original_output rest 64 (by decide) initial zero weight

theorem candidate_output_of_run (rest : Algebra Carrier) (initial final : State Carrier)
    (executed : run (model rest) (candidateSource 64).surfaceBody initial = some final)
    (zero : ∀ k, Cell.read .bf16 (initial.mem "x" k) = .inl zero16)
    (weight : ∀ k, Cell.read .bf16 (initial.mem "weight" k) = weightValue k) :
    final.mem "out" 0 = Cell.mk .bf16 (.inl nan16 : Carrier) := by
  have same := Option.some.inj ((candidateExecution rest 64 initial).property.symm.trans executed)
  rw [←same]
  exact candidate_output rest 64 (by decide) initial zero weight

theorem witness_safe (rest : Algebra Carrier) (candidate : Bool) :
    ScheduleSafe witnessBounds [{kernel := source candidate,backend := model rest,pids := fun _ => 0}] witnessState := by
  rw [scheduleSafe_singleton]
  cases candidate
  · exact original_safe rest 64 (by decide) witnessBounds (by simp [witnessBounds,io])
      (by simp [witnessBounds,io]) (by simp [witnessBounds,io]) _
  · exact candidate_safe rest 64 (by decide) witnessBounds (by simp [witnessBounds,io])
      (by simp [witnessBounds,io]) (by simp [witnessBounds,io]) _

theorem witness_outputs (rest : Algebra Carrier) :
    ∃ left right,
    runSchedule [{kernel := source Bool.false,backend := model rest,pids := fun _ => 0}] witnessState = some left ∧
    runSchedule [{kernel := source Bool.true,backend := model rest,pids := fun _ => 0}] witnessState = some right ∧
    left.mem "out" 0 = Cell.mk .bf16 (.inl one16 : Carrier) ∧
    right.mem "out" 0 = Cell.mk .bf16 (.inl nan16 : Carrier) := by
  let job : Invocation Carrier := {kernel := source Bool.false,backend := model rest,pids := fun _ => 0}
  let seed := job.initial witnessState
  obtain ⟨left,leftRun⟩ : ∃ final, run (model rest) (originalSource 64).surfaceBody seed = some final :=
    ⟨_,(originalExecution rest 64 seed).property⟩
  obtain ⟨right,rightRun⟩ : ∃ final, run (model rest) (candidateSource 64).surfaceBody seed = some final :=
    ⟨_,(candidateExecution rest 64 seed).property⟩
  have zero : ∀ k, Cell.read .bf16 (seed.mem "x" k) = .inl zero16 := by
    intro k
    simp [seed,Invocation.initial_mem,witnessState,Cell.read_same]
  have weight : ∀ k, Cell.read .bf16 (seed.mem "weight" k) = weightValue k := by
    intro k
    simp [seed,Invocation.initial_mem,witnessState,Cell.read_same]
  refine ⟨left,right,?_,?_,original_output_of_run rest seed left leftRun zero weight,
    candidate_output_of_run rest seed right rightRun zero weight⟩
  · simpa [source,runSchedule_singleton,Invocation.run,FP.Structural.exec,seed,job] using leftRun
  · simpa [source,runSchedule_singleton,Invocation.run,FP.Structural.exec,seed,job] using rightRun

#axiomsClean witness_in_bounds
#axiomsClean witness_input_cells
#axiomsClean original_output_of_run
#axiomsClean candidate_output_of_run
#axiomsClean witness_safe
#axiomsClean witness_outputs
end
end VeriTile.Bench.Lemmas.EmbeddingOneHot.SourceGraph
