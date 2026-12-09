import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.fused_recurrent_delta.Proofs.IOPair

/-! Public rounded-real FP equivalence for one program of the fused recurrent
delta-rule forward or backward kernel and its optimized candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FusedRecurrentDelta.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelProgram
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The selected source with its runtime scale, for program `(bh, iv)`. -/
def launch (kind : KernelProgram.Kind) (optimized : Bool) (s : Shape) (f : Flags) (scale : ℝ)
    (bh iv : Nat) : KernelLaunch :=
  .ofInvocations (RuntimeIO.source kind optimized s f)
    [RuntimeIO.invocation Exact.back kind optimized s f scale bh iv]

namespace IO.FP
/-- The inputs and outputs of the selected kernel for program `(bh, iv)`. -/
def io (kind : KernelProgram.Kind) (s : Shape) (f : Flags) (scale : ℝ) (bh iv : Nat) : ProgramIO Ext Ext :=
  windows (RuntimeIO.io Exact.back kind Bool.false s f scale bh iv)

/-- No condition beyond the call. -/
def admissible (kind : KernelProgram.Kind) (s : Shape) (f : Flags) (scale : ℝ) (bh iv : Nat) (_xs : (io kind s f scale bh iv).Inputs) : Prop :=
  True
end IO.FP

section
variable (kind : KernelProgram.Kind) (s : Shape) (f : Flags) (scale : ℝ) (bh iv : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io kind s f scale bh iv) (IO.FP.admissible kind s f scale bh iv) where
  launches := fun _ => [launch kind Bool.false s f scale bh iv]
  outputPrecision := ((IO.FP.io kind s f scale bh iv).outputs.map (·.dtype))

/-- The optimized candidate drops the zero key-grid output-address term. -/
def candidate : RoundedKernelPair.Program (IO.FP.io kind s f scale bh iv) (IO.FP.admissible kind s f scale bh iv) where
  launches := fun _ => [launch kind Bool.true s f scale bh iv]
  outputPrecision := ((IO.FP.io kind s f scale bh iv).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original kind s f scale bh iv ≡[R] candidate kind s f scale bh iv

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem kind s f scale bh iv R

end

end
end VeriTile.Bench.Repairs.FusedRecurrentDelta.RoundedFP
