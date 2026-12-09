import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.token_attn_reduceV.Proofs.AffineEquivalence

/-! Public rounded-real FP equivalence for the gathered PV reduction and its
affine-address candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.TokenAttnReduceVGridYChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open TokenAttnReduceV
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program `(batch, head)` of the complete grid, with fresh registers,
as in the source invocations. -/
def launch (kernel : ComputeKernel) (B H : Nat) : KernelLaunch :=
  ⟨kernel, (Grid.fullGrid B H).map fun pid =>
    { clearRegisters := Bool.true
      pids := fun ax => if ax = 0 then pid.1 else if ax = 1 then pid.2 else 0
      numPids := some fun _ => 0 }⟩

namespace IO.FP
/-- The signed lengths, starts, requests and token table, the probabilities and
values, and the output rows. -/
def io (p : Parameters) (B H : Nat) (counts : Fin B → Nat) : ProgramIO Ext Ext :=
  ofMemory (Interface.memory Ext p B H counts)

/-- The existing region separation, unique-store and length conditions. -/
def admissible (p : Parameters) (B H : Nat) (counts : Fin B → Nat) (xs : (io p B H counts).Inputs) : Prop :=
  Grid.Separate p ∧ Grid.Unique p (Grid.fullGrid B H) ∧ Interface.LengthsMatch p B H counts xs
end IO.FP

section
variable (p : Parameters) (B H : Nat) (counts : Fin B → Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p B H counts) (IO.FP.admissible p B H counts) where
  launches := fun _ => [launch (kernel p) B H]
  outputPrecision := ((IO.FP.io p B H counts).outputs.map (·.dtype))

/-- The candidate forms addresses with scalar affine offsets. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p B H counts) (IO.FP.admissible p B H counts) where
  launches := fun _ => [launch (affineKernel p) B H]
  outputPrecision := ((IO.FP.io p B H counts).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p B H counts ≡[R] candidate p B H counts

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p B H counts R

end

end
end VeriTile.Bench.Repairs.TokenAttnReduceVGridYChecked.RoundedFP
