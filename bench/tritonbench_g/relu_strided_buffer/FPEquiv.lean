import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.relu_strided_buffer.Proofs.SourceEquivalence
import bench.tritonbench_g.relu_strided_buffer.IO

/-! Public rounded-real FP equivalence for the strided-buffer ReLU kernel and its
folded-tile-count candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ReluStridedBuffer.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open TritonBenchG.ReluStridedBuffer
open SignedView
open Whole
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The selected source kernel for these views. -/
def sourceOf (folded : Bool) (x y : SignedView.View) (n : Nat) : ComputeKernel :=
  if folded then foldedKernel (parameters (Raw.arguments x y n))
  else kernel (parameters (Raw.arguments x y n))

/-- Every program of the complete grid, with the grid size installed. -/
def jobs (folded : Bool) (x y : SignedView.View) (n : Nat) : List (Invocation Ext) :=
  (List.range (Raw.arguments x y n).C).map (ReluIO.invocation Exact.back folded x y n)

namespace IO.FP
/-- The signed-strided FP32 input and output views of length `n`. -/
def io (x y : SignedView.View) (n : Nat) : ProgramIO Ext Ext :=
  windows (ReluIO.kernelIO Exact.back Bool.false x y n)

/-- No condition: the old theorem holds for all parameters and memories. -/
def admissible (x y : SignedView.View) (n : Nat) (_xs : (io x y n).Inputs) : Prop :=
  True
end IO.FP

section
variable (x y : SignedView.View) (n : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io x y n) (IO.FP.admissible x y n) where
  launches := fun _ => [.ofInvocations (sourceOf Bool.false x y n) (jobs Bool.false x y n)]
  outputPrecision := ((IO.FP.io x y n).outputs.map (·.dtype))

/-- The candidate folds the unused integer tile count. -/
def candidate : RoundedKernelPair.Program (IO.FP.io x y n) (IO.FP.admissible x y n) where
  launches := fun _ => [.ofInvocations (sourceOf Bool.true x y n) (jobs Bool.true x y n)]
  outputPrecision := ((IO.FP.io x y n).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original x y n ≡[R] candidate x y n

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem x y n R

end

end
end VeriTile.Bench.Repairs.ReluStridedBuffer.RoundedFP
