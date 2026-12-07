import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.cross_entropy_ops.Proofs.PairEquivalence

/-! Public rounded-real FP equivalence for one program of the cross-entropy forward
and backward kernels and their index-commuted candidates.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.CrossEntropyOps.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- One program `(row, block)` with the runtime smoothing, square scale, logit
scale and class count. -/
def launch (kernel : ComputeKernel) (p : Parameters) (args : RuntimeArgs.Values Ext)
    (backward : Bool) (row block : Nat) : KernelLaunch :=
  .ofInvocations kernel [Interface.invocation Exact.back p args backward row block]

namespace IO.FP
/-- The logits row and label, and the LSE, loss and z-loss cells forward; with the
LSE and upstream gradient, the gradient block backward. -/
def io (backward : Bool) (p : Parameters) (row block : Nat) (args : RuntimeArgs.Values Ext) : ProgramIO Ext Ext :=
  if backward then windows (Interface.Backward.programIO Exact.back p args row block)
  else windows (Interface.Forward.programIO Exact.back p args row block)

/-- The existing block and output-separation conditions of the forward kernel. -/
def admissible (backward : Bool) (p : Parameters) (row block : Nat) (args : RuntimeArgs.Values Ext) (_xs : (io backward p row block args).Inputs) : Prop :=
  backward = Bool.false → 0 < p.block ∧ p.lse ≠ p.logits ∧ p.lse ≠ p.loss ∧
    p.zloss ≠ p.lse ∧ p.zloss ≠ p.loss
end IO.FP

section
variable (p : Parameters) (row block : Nat) (args : RuntimeArgs.Values Ext)

/-- The forward source. -/
def originalForward : RoundedKernelPair.Program (IO.FP.io Bool.false p row block args) (IO.FP.admissible Bool.false p row block args) where
  launches := fun _ => [launch (forwardSyntax p) p args Bool.false row block]
  outputPrecision := ((IO.FP.io Bool.false p row block args).outputs.map (·.dtype))

/-- The forward candidate commutes the integer column product. -/
def candidateForward : RoundedKernelPair.Program (IO.FP.io Bool.false p row block args) (IO.FP.admissible Bool.false p row block args) where
  launches := fun _ => [launch (forwardIndexCommutedSyntax p) p args Bool.false row block]
  outputPrecision := ((IO.FP.io Bool.false p row block args).outputs.map (·.dtype))

/-- The backward source. -/
def originalBackward : RoundedKernelPair.Program (IO.FP.io Bool.true p row block args) (IO.FP.admissible Bool.true p row block args) where
  launches := fun _ => [launch (backwardSyntax p) p args Bool.true row block]
  outputPrecision := ((IO.FP.io Bool.true p row block args).outputs.map (·.dtype))

/-- The backward candidate commutes the integer column product. -/
def candidateBackward : RoundedKernelPair.Program (IO.FP.io Bool.true p row block args) (IO.FP.admissible Bool.true p row block args) where
  launches := fun _ => [launch (backwardIndexCommutedSyntax p) p args Bool.true row block]
  outputPrecision := ((IO.FP.io Bool.true p row block args).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemForward (R : Rules) : Prop :=
  originalForward p row block args ≡[R] candidateForward p row block args

abbrev inequivalenceProblemForward (R : Rules) : Prop := ¬ equivalenceProblemForward p row block args R

def equivalenceProblemBackward (R : Rules) : Prop :=
  originalBackward p row block args ≡[R] candidateBackward p row block args

abbrev inequivalenceProblemBackward (R : Rules) : Prop := ¬ equivalenceProblemBackward p row block args R

end

end
end VeriTile.Bench.Repairs.CrossEntropyOps.RoundedFP
