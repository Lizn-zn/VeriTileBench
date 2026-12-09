import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.triton_linear_activation.Proofs.Pair

/-! Public rounded-real FP equivalence for one program of the fused linear-activation
kernel and its shift-strength-reduced candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelSource
open KernelContract
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- One program with program id `pid` on axis 0, as in the source invocation. -/
def launch (kernel : ComputeKernel) (pid : Nat) : KernelLaunch :=
  ⟨kernel, [{ pids := fun _ => pid, setPids := fun ax => ax == 0 }]⟩

namespace IO.FP
/-- The input, weight and optional bias tiles of program `pid`, and its output and
optional saved pre-activation tiles. -/
def io (mode : Mode) (p : Parameters) (pid : Nat) : ProgramIO Ext Ext :=
  ofMemory (LinearIO.memory Ext mode p pid)

/-- The existing block, stride and output-separation conditions. -/
def admissible (mode : Mode) (p : Parameters) (pid : Nat) (_xs : (io mode p pid).Inputs) : Prop :=
  0 < p.blockInner ∧ CanonicalStrides p ∧ p.saved ≠ p.output
end IO.FP

section
variable (mode : Mode) (p : Parameters) (pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io mode p pid) (IO.FP.admissible mode p pid) where
  launches := fun _ => [launch (source mode p) pid]
  outputPrecision := ((IO.FP.io mode p pid).outputs.map (·.dtype))

/-- The candidate uses integer shift strength reduction at GROUP_M=8. -/
def candidate : RoundedKernelPair.Program (IO.FP.io mode p pid) (IO.FP.admissible mode p pid) where
  launches := fun _ => [launch (CandidateSource.source mode p) pid]
  outputPrecision := ((IO.FP.io mode p pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original mode p pid ≡[R] candidate mode p pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem mode p pid R

end

end
end VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
