import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.triton_conv2d_fwd.Proofs.Pair

/-! Public rounded-real FP equivalence for the direct 2D convolution and its
fixed-128 row-base candidate over the complete three-axis grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.Conv2d.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelNumeric
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete three-axis grid. -/
def launch (kernel : ComputeKernel) (s : Shape) : KernelLaunch :=
  ⟨kernel, (programs s).map fun pid =>
    { pids := fun k => if k = 0 then pid.1 else if k = 1 then pid.2.1
        else if k = 2 then pid.2.2 else 0 }⟩

namespace IO.FP
/-- The input and weight tensors at their strided addresses and the output tensor. -/
def io (s : Shape) : ProgramIO Ext Ext :=
  { inputs := ConvIO.inputChannels s
    outputs := ConvIO.outputChannels s
    buffers := ["input", "weight", "output"]
    read := fun i _ => ConvIO.readAddress s i
    inputMask := fun _ _ _ => True
    write := Fin.cases (fun _ => ConvIO.outputAddress s) (fun i => Fin.elim0 i)
    outputMask := fun _ _ _ => True
    scratch := []
    scratchWrite := fun i => Fin.elim0 i
    scratchMask := fun i => Fin.elim0 i
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- The existing shape condition. -/
def admissible (s : Shape) (_xs : (io s).Inputs) : Prop :=
  Valid s
end IO.FP

section
variable (s : Shape) (f : Flags)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io s) (IO.FP.admissible s) where
  launches := fun _ => [launch (Pair.originalKernel s f) s]
  outputPrecision := ((IO.FP.io s).outputs.map (·.dtype))

/-- The candidate strength-reduces the fixed-128 row base. -/
def candidate : RoundedKernelPair.Program (IO.FP.io s) (IO.FP.admissible s) where
  launches := fun _ => [launch (Pair.kernel s f) s]
  outputPrecision := ((IO.FP.io s).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original s f ≡[R] candidate s f

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem s f R

end

end
end VeriTile.Bench.Repairs.Conv2d.RoundedFP
