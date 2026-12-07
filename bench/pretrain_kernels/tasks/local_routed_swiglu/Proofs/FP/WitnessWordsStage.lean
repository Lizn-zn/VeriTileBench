import bench.pretrain_kernels.tasks.local_routed_swiglu.Proofs.FP.Readback
import bench.pretrain_kernels.tasks.local_routed_swiglu.Proofs.FP.SafetyStage
import bench.support.FP.PortTable

namespace VeriTile.Triton.FP.RoutedSwiGLU
open VeriTile Triton FP.Structural
open VeriTile.Triton.FP.RotaryPair (Carrier toSingle toBF bfOne bfZero singleOne)
noncomputable section
set_option maxRecDepth 12500
set_option maxHeartbeats 10500000

def bfNine := FP.Value.ofBits .bf16 0x4110
def singleNine := FP.Value.ofBits .fp32 0x41100000
def expected (candidate : Bool) : FP.Value .bf16 :=
  FP.Value.ofBits .bf16 (if candidate then 0x40d2 else 0x40d3)

def payload (off : Nat) : FP.Value .bf16 :=
  if off=0 then bfOne else if off=640 then bfNine else bfZero

def witnessState : State Carrier where
  mem := fun r off =>
    if r="input0" then Cell.mk .bf16 (.bf (payload off))
    else if r="input1" then Cell.mk .bf16 (.bf bfOne)
    else Cell.mk .bf16 (.bf bfZero)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

theorem gate_load : (witnessState.mem "input0" 0).read .bf16 = .bf bfOne := by
  simp [witnessState,Cell.read_same,payload]
theorem up_load : (witnessState.mem "input0" 640).read .bf16 = .bf bfNine := by
  simp [witnessState,Cell.read_same,payload]
theorem weight_load : (witnessState.mem "input1" 0).read .bf16 = .bf bfOne := by
  simp [witnessState,Cell.read_same]

theorem widen (rest : Algebra Carrier) (w : FP.Value .bf16) :
    (model rest).cast (some .fp32) .bf16 .real (.bf w) = .sf (FP.cast .fp32 .ieeeValue w) := rfl
theorem narrow (rest : Algebra Carrier) (w : FP.Value .fp32) :
    (model rest).cast none .real .bf16 (.sf w) = .bf (FP.cast .bf16 .ieeeValue w) := rfl
theorem cast_bf (rest : Algebra Carrier) (w : FP.Value .bf16) :
    (model rest).cast none .bf16 .bf16 (.bf w) = .bf w := rfl
theorem cast_real (rest : Algebra Carrier) (w : FP.Value .fp32) :
    (model rest).cast (some .fp32) .real .real (.sf w) = .sf w := rfl
theorem fp32_load (rest : Algebra Carrier) (w : FP.Value .fp32) :
    (model rest).fp32Load (.sf w) = .sf w := rfl

theorem multiply_single (rest : Algebra Carrier) (candidate : Bool) (a b : FP.Value .fp32) :
    (model rest).binary (if candidate then none else some .fp32) .real .mul (.sf a) (.sf b) =
      .sf (FP.mul .ieeeValue a b) := by cases candidate <;> rfl
theorem multiply_bf (rest : Algebra Carrier) (a b : FP.Value .bf16) :
    (model rest).binary none .bf16 .mul (.bf a) (.bf b) = .bf (FP.mul .ieeeValue a b) := rfl

theorem sigmoid_at_one (rest : Algebra Carrier) :
    (model rest).unary (some .fp32) .sigmoid (.sf singleOne) = .sf sigmoidOne := by
  simp only [model,toSingle,and_self,if_pos rfl,if_true]

theorem widen_one : FP.cast .fp32 .ieeeValue bfOne = singleOne := by kernel_decide
theorem widen_nine : FP.cast .fp32 .ieeeValue bfNine = singleNine := by kernel_decide

theorem single_plain (rest : Algebra Carrier) (a b : FP.Value .fp32) :
    (model rest).binary (some .fp32) .real .mul (.sf a) (.sf b) = .sf (FP.mul .ieeeValue a b) :=
  multiply_single rest Bool.false a b
theorem single_inferred (rest : Algebra Carrier) (a b : FP.Value .fp32) :
    (model rest).binary none .real .mul (.sf a) (.sf b) = .sf (FP.mul .ieeeValue a b) :=
  multiply_single rest Bool.true a b

theorem value_at_zero (rest : Algebra Carrier) (candidate : Bool) :
    outputValue (model rest) candidate (.bf bfOne) (.bf bfNine) (.bf bfOne) = .bf (expected candidate) := by
  cases candidate
  · simp only [outputValue,Bool.false_eq_true,if_false,widen,widen_one,widen_nine,sigmoid_at_one,
      single_plain,cast_real,fp32_load,narrow,multiply_bf,cast_bf]
    exact congrArg Carrier.bf (by kernel_decide)
  · simp only [outputValue,if_true,widen,widen_one,sigmoid_at_one,single_inferred,narrow,cast_bf,multiply_bf]
    exact congrArg Carrier.bf (by kernel_decide)

theorem output_distinct :
    (Cell.mk .bf16 (.bf (expected Bool.false)) : Cell Carrier) ≠ Cell.mk .bf16 (.bf (expected Bool.true)) := by
  intro same
  have bitEq := congrArg (fun c : Cell Carrier => (toBF (c.read .bf16)).bits.toNat) same
  change 0x40d3=0x40d2 at bitEq
  omega

#axiomsClean gate_load
#axiomsClean up_load
#axiomsClean weight_load
#axiomsClean sigmoid_at_one
#axiomsClean value_at_zero
#axiomsClean output_distinct
end
end VeriTile.Triton.FP.RoutedSwiGLU
