import bench.tritonbench_g.attention_kernel_aligned.FPEquiv
import bench.tritonbench_g.attention_kernel_aligned.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StatementCongruence
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
def primitives (r : Rounding) (plans : Plans) : Primitives Ext where
  literal := (model r plans).literal
  negInf := (model r plans).negInf
  binary := (model r plans).binary
  unary := (model r plans).unary
  cast := (model r plans).cast
  max := (model r plans).reduceMax
  sum := (model r plans).reduceSum
  dot := fun p l rr o opts {_} {_} {_} {_} a b =>
    ((model r plans).dotTyped p l rr o opts a b).getD (fun _=>defaultValue _)

abbrev old (r : Rounding) (plans : Plans) := FPValue.backend (model r plans) (primitives r plans)

@[simp] theorem half_dot (r : Rounding) (plans : Plans) (p : Option ComputeDType) (out : FloatDType)
    (opts : DotOptions) {batch : TileShape} {m k n : Nat}
    (a : Values Ext .fp16 (batch++[m,k])) (b : Values Ext .fp16 (batch++[k,n])) :
    (old r plans).dotTyped p .fp16 .fp16 out opts a b =
      (model r plans).dotTyped p .fp16 .fp16 out opts a b := by
  simp [model,FP.ScalarReduction.algebra,algebraOf,old,FPValue.backend,primitives,dotSpec,format]

@[simp] theorem bfloat_dot (r : Rounding) (plans : Plans) (p : Option ComputeDType) (out : FloatDType)
    (opts : DotOptions) {batch : TileShape} {m k n : Nat}
    (a : Values Ext .bf16 (batch++[m,k])) (b : Values Ext .bf16 (batch++[k,n])) :
    (old r plans).dotTyped p .bf16 .bf16 out opts a b =
      (model r plans).dotTyped p .bf16 .bf16 out opts a b := by
  simp [model,FP.ScalarReduction.algebra,algebraOf,old,FPValue.backend,primitives,dotSpec,format]

@[simp] theorem compareEq_same (r : Rounding) (plans : Plans) :
    (old r plans).compareEq=(model r plans).compareEq:=rfl

@[simp] theorem compareLt_same (r : Rounding) (plans : Plans) :
    (old r plans).compareLt=(model r plans).compareLt:=rfl

@[simp] theorem compareLe_same (r : Rounding) (plans : Plans) :
    (old r plans).compareLe=(model r plans).compareLe:=rfl

@[simp] theorem fromInt_same (r : Rounding) (plans : Plans) :
    (old r plans).fromInt=(model r plans).fromInt:=rfl

@[simp] theorem fromNat_same (r : Rounding) (plans : Plans) :
    (old r plans).fromNat=(model r plans).fromNat:=rfl

@[simp] theorem fp32Load_same (r : Rounding) (plans : Plans) :
    (old r plans).fp32Load=(model r plans).fp32Load:=rfl

@[simp] theorem cast_same (r : Rounding) (plans : Plans) :
    (old r plans).cast=(model r plans).cast:=rfl

@[simp] theorem unary_same (r : Rounding) (plans : Plans) :
    (old r plans).unary=(model r plans).unary:=rfl

@[simp] theorem binary_same (r : Rounding) (plans : Plans) :
    (old r plans).binary=(model r plans).binary:=rfl

@[simp] theorem negInf_same (r : Rounding) (plans : Plans) :
    (old r plans).negInf=(model r plans).negInf:=rfl

@[simp] theorem literal_same (r : Rounding) (plans : Plans) :
    (old r plans).literal=(model r plans).literal:=rfl

@[simp] theorem max_same (r : Rounding) (plans : Plans) (p : Option ComputeDType)
    {shape : TileShape} (ax : Fin shape.length) (keep : Bool) (v : Values Ext .real shape) :
    (old r plans).reduceMax p ax keep v=(model r plans).reduceMax p ax keep v:=rfl
@[simp] theorem sum_same (r : Rounding) (plans : Plans) (p : Option ComputeDType)
    {shape : TileShape} (ax : Fin shape.length) (keep : Bool) (v : Values Ext .real shape) :
    (old r plans).reduceSum p ax keep v=(model r plans).reduceSum p ax keep v:=rfl
@[simp] theorem zero_same (r : Rounding) (plans : Plans) (p : Option ComputeDType) (d : TileDType) :
    boundaryZero (old r plans) p d=boundaryZero (model r plans) p d:=by cases d <;> rfl

def prefixCode (bf16 : Bool) (p : Parameters) := if bf16 then BF16.Source.prologue p else Source.prologue p
def inner (bf16 : Bool) (p : Parameters) := if bf16 then BF16.Source.body p else Source.body p
def suffix (bf16 : Bool) (p : Parameters) := if bf16 then BF16.Source.epilogue p else Source.epilogue p
#axiomsClean half_dot
#axiomsClean bfloat_dot
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
