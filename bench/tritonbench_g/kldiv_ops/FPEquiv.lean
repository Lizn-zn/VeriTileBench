import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.kldiv_ops.IO

/-! Public rounded-real FP equivalence for the KL-divergence forward and backward
kernels and their commuted output-row pointer candidates over the complete row grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.KldivOps.Kernel.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.KldivOps
open Interface
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The selected KL kernel. -/
inductive Pass
  | forward
  | backward

namespace IO.FP
/-- Forward: predictions and targets, and the elementwise or per-row output.
Backward: targets and the full prediction derivative. -/
def io (p : Parameters) (red : Nat) (pass : Pass) : ProgramIO Ext Ext :=
  match pass with
  | .forward => ofMemory (forwardMemory Ext p red)
  | .backward => ofMemory (backwardMemory Ext p)

/-- The existing conditions: a positive block, a separate output region from the
targets and, for the forward pass, from the predictions. -/
def admissible (p : Parameters) (red : Nat) (pass : Pass) (_xs : (io p red pass).Inputs) : Prop :=
  0 < p.block ∧ p.T ≠ p.O ∧ (pass = .forward → p.Y ≠ p.O)
end IO.FP

section
variable (p : Parameters) (flag : Bool) (red : Nat) (eps : Ext)

/-- The forward source with the runtime FP32 epsilon, one program per row. -/
def originalForward : RoundedKernelPair.Program (IO.FP.io p red .forward) (IO.FP.admissible p red .forward) where
  launches := fun _ => [.grid (KernelDSL.forward p flag red) p.rows [⟨"eps", .real, [], fun _ => eps⟩]]
  outputPrecision := ((IO.FP.io p red .forward).outputs.map (·.dtype))

/-- The forward candidate commutes the signed output-row pointer product. -/
def candidateForward : RoundedKernelPair.Program (IO.FP.io p red .forward) (IO.FP.admissible p red .forward) where
  launches := fun _ => [.grid (KernelDSL.forwardCandidate p flag red) p.rows [⟨"eps", .real, [], fun _ => eps⟩]]
  outputPrecision := ((IO.FP.io p red .forward).outputs.map (·.dtype))

/-- The backward source, one program per row. -/
def originalBackward : RoundedKernelPair.Program (IO.FP.io p red .backward) (IO.FP.admissible p red .backward) where
  launches := fun _ => [.grid (KernelDSL.backward p flag) p.rows]
  outputPrecision := ((IO.FP.io p red .backward).outputs.map (·.dtype))

/-- The backward candidate commutes the signed output-row pointer product. -/
def candidateBackward : RoundedKernelPair.Program (IO.FP.io p red .backward) (IO.FP.admissible p red .backward) where
  launches := fun _ => [.grid (KernelDSL.backwardCandidate p flag) p.rows]
  outputPrecision := ((IO.FP.io p red .backward).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemForward (R : Rules) : Prop :=
  originalForward p flag red eps ≡[R] candidateForward p flag red eps

abbrev inequivalenceProblemForward (R : Rules) : Prop := ¬ equivalenceProblemForward p flag red eps R

def equivalenceProblemBackward (R : Rules) : Prop :=
  originalBackward p flag red ≡[R] candidateBackward p flag red

abbrev inequivalenceProblemBackward (R : Rules) : Prop := ¬ equivalenceProblemBackward p flag red R

end

end
end VeriTile.Bench.Repairs.KldivOps.Kernel.RoundedFP
