import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.attention_forward_triton.Proofs.HoistedIO

/-! Public rounded-real FP equivalence for the attention forward kernel and
its hoisted head-mask candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.AttentionForwardTriton
open Source Whole
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid, with fresh registers. -/
def launch (kernel : ComputeKernel) (p : Parameters) : KernelLaunch :=
  ⟨kernel, (programs (grid p)).map fun pid =>
    { clearRegisters := Bool.true, pids := ids pid, numPids := some (dimensions (grid p)) }⟩

namespace IO.FP
/-- The complete Q, K, V, scale and output arrays of the source call. -/
def io (p : Parameters) : ProgramIO Ext Ext :=
  ofMemory (AttentionIO.memory (A := Ext) p)

/-- The existing launch conditions: separated regions and injective output addresses. -/
def admissible (p : Parameters) (_vals : (io p).Inputs) : Prop :=
  Separated p ∧ RawKernel.OutputInjective p
end IO.FP

section
variable (p : Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [launch (Source.kernel p) p]
  outputPrecision := [.real]

/-- The candidate hoists the head mask out of the key loop. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [launch (HoistedSource.kernel p) p]
  outputPrecision := [.real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
