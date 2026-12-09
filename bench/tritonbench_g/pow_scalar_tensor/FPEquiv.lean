import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.pow_scalar_tensor.IO

/-! Public rounded-real FP equivalence for the scalar-base power kernel and its
index-commuted candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.PowScalarTensor.Checked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.ReluStridedBuffer
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The selected source kernel for these views and base. -/
def sourceOf (candidate : Bool) (base : ℝ) (input output : SignedView.View) (n : Nat) :
    ComputeKernel :=
  sourceKernel (parameters base (KernelInterface.arguments input output n)) candidate

/-- Every program of the complete grid, with the grid size installed. -/
def jobs (candidate : Bool) (base : ℝ) (input output : SignedView.View) (n : Nat) :
    List (Invocation Ext) :=
  (List.range (KernelInterface.arguments input output n).C).map
    (Interface.invocation Exact.back base candidate input output n)

namespace IO.FP
/-- The strided input and output views of length `n`. -/
def io (_base : ℝ) (input output : SignedView.View) (n : Nat) : ProgramIO Ext Ext :=
  ofMemory (Interface.memory Ext input output n)

/-- No condition: the old theorem holds for all parameters. -/
def admissible (base : ℝ) (input output : SignedView.View) (n : Nat) (_xs : (io base input output n).Inputs) : Prop :=
  True
end IO.FP

section
variable (base : ℝ) (input output : SignedView.View) (n : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io base input output n) (IO.FP.admissible base input output n) where
  launches := fun _ => [.ofInvocations (sourceOf Bool.false base input output n)
      (jobs Bool.false base input output n)]
  outputPrecision := ((IO.FP.io base input output n).outputs.map (·.dtype))

/-- The candidate commutes an integer index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io base input output n) (IO.FP.admissible base input output n) where
  launches := fun _ => [.ofInvocations (sourceOf Bool.true base input output n)
      (jobs Bool.true base input output n)]
  outputPrecision := ((IO.FP.io base input output n).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original base input output n ≡[R] candidate base input output n

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem base input output n R

end

end
end VeriTile.Bench.Repairs.PowScalarTensor.Checked.RoundedFP
