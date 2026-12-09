import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.token_attn_mistral.Proofs.AffineEquivalence

/-! Public rounded-real FP equivalence for the Mistral token-attention value
reduction and its affine-address candidate over the given work list.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.TokenAttnMistralGridYChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open TokenAttnMistral
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- One program per work item, with program ids `(batch, head)` and fresh
registers, as in the source invocations. -/
def launch (kernel : ComputeKernel) (work : List Grid.PID) : KernelLaunch :=
  ⟨kernel, work.map fun pid =>
    { clearRegisters := Bool.true
      pids := fun ax => if ax = 0 then pid.1 else if ax = 1 then pid.2 else 0
      numPids := some fun _ => 0 }⟩

namespace IO.FP
/-- The signed metadata, token table, probabilities and values of each work item,
and its output row. -/
def io (p : Parameters) (work : List Grid.PID) (counts : Fin work.length → Nat) : ProgramIO Ext Ext :=
  ofMemory (Ports.memory p work counts)

/-- The existing region separation, unique-store and metadata conditions. -/
def admissible (p : Parameters) (work : List Grid.PID) (counts : Fin work.length → Nat) (xs : (io p work counts).Inputs) : Prop :=
  Grid.Separate p ∧ Grid.Unique p work ∧ Ports.Domain p work counts xs
end IO.FP

section
variable (p : Parameters) (work : List Grid.PID) (counts : Fin work.length → Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p work counts) (IO.FP.admissible p work counts) where
  launches := fun _ => [launch (kernel p) work]
  outputPrecision := ((IO.FP.io p work counts).outputs.map (·.dtype))

/-- The candidate forms addresses with scalar affine offsets. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p work counts) (IO.FP.admissible p work counts) where
  launches := fun _ => [launch (affineKernel p) work]
  outputPrecision := ((IO.FP.io p work counts).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p work counts ≡[R] candidate p work counts

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p work counts R

end

end
end VeriTile.Bench.Repairs.TokenAttnMistralGridYChecked.RoundedFP
