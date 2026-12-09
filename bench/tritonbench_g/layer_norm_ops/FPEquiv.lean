import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.layer_norm_ops.Proofs.PairEquivalence

/-! Public rounded-real FP equivalence for one program of the LayerNorm/RMSNorm forward
and backward kernels and their candidates.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.LayerNormOps.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The selected kernel and its parameters. -/
inductive Selected
  | forward (p : ForwardParameters)
  | backward (p : BackwardParameters)

namespace IO.FP
/-- The row inputs, optional residual, weight and bias, and the outputs and statistics
forward; the saved inputs, statistics and upstream gradient, and the gradients
backward. -/
def io (k : Selected) (pid : Nat) : ProgramIO Ext Ext :=
  match k with
  | .forward p => windows (Interface.forwardIO Exact.back p pid)
  | .backward p => windows (Interface.backwardIO Exact.back p pid)

/-- The existing forward or backward admissibility of the call. -/
def admissible (k : Selected) (pid : Nat) (_xs : (io k pid).Inputs) : Prop :=
  match k with
  | .forward p => KernelExecution.ForwardAdmissible p
  | .backward p => KernelReadback.Admissible p
end IO.FP

section
variable (p₁ : ForwardParameters) (p₂ : BackwardParameters) (pid : Nat)

/-- The forward source. -/
def originalForward : RoundedKernelPair.Program (IO.FP.io (.forward p₁) pid) (IO.FP.admissible (.forward p₁) pid) where
  launches := fun _ => [.at (forwardKernel p₁) pid]
  outputPrecision := ((IO.FP.io (.forward p₁) pid).outputs.map (·.dtype))

/-- The forward candidate reuses its column mask. -/
def candidateForward : RoundedKernelPair.Program (IO.FP.io (.forward p₁) pid) (IO.FP.admissible (.forward p₁) pid) where
  launches := fun _ => [.at (forwardMaskReusedKernel p₁) pid]
  outputPrecision := ((IO.FP.io (.forward p₁) pid).outputs.map (·.dtype))

/-- The backward source. -/
def originalBackward : RoundedKernelPair.Program (IO.FP.io (.backward p₂) pid) (IO.FP.admissible (.backward p₂) pid) where
  launches := fun _ => [.at (backwardKernel p₂) pid]
  outputPrecision := ((IO.FP.io (.backward p₂) pid).outputs.map (·.dtype))

/-- The backward candidate reuses the scalar row start. -/
def candidateBackward : RoundedKernelPair.Program (IO.FP.io (.backward p₂) pid) (IO.FP.admissible (.backward p₂) pid) where
  launches := fun _ => [.at (backwardRowStartReusedKernel p₂) pid]
  outputPrecision := ((IO.FP.io (.backward p₂) pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemForward (R : Rules) : Prop :=
  originalForward p₁ pid ≡[R] candidateForward p₁ pid

abbrev inequivalenceProblemForward (R : Rules) : Prop := ¬ equivalenceProblemForward p₁ pid R

def equivalenceProblemBackward (R : Rules) : Prop :=
  originalBackward p₂ pid ≡[R] candidateBackward p₂ pid

abbrev inequivalenceProblemBackward (R : Rules) : Prop := ¬ equivalenceProblemBackward p₂ pid R

end

end
end VeriTile.Bench.Repairs.LayerNormOps.RoundedFP
