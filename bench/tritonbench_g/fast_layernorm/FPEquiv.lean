import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.fast_layernorm.IO

/-! Public rounded-real FP equivalence for one program of the fast layer-norm
forward, backward and affine-gradient kernels and their candidates.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FastLayernorm.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Interface
open IOPair
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The masked row windows of the selected stage at program `pid`. -/
def io (stage : Stage) : ProgramIO Ext Ext :=
  windows (IOPair.io Exact.back stage)

/-- No discrete input condition beyond the shapes. -/
def admissible (stage : Stage) (_xs : (io stage).Inputs) : Prop :=
  True
end IO.FP

section
variable (stage : Stage)

/-- The source of the selected stage at its program. -/
def original : RoundedKernelPair.Program (IO.FP.io stage) (IO.FP.admissible stage) where
  launches := fun xs => KernelLaunch.each ((IOPair.io Exact.back stage).schedule xs)
  outputPrecision := ((IO.FP.io stage).outputs.map (·.dtype))

/-- Forward and backward commute an index product; affine uses direct offsets. -/
def candidate : RoundedKernelPair.Program (IO.FP.io stage) (IO.FP.admissible stage) where
  launches := fun xs => KernelLaunch.each ((IOPair.variant Exact.back stage).schedule xs)
  outputPrecision := ((IO.FP.io stage).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original stage ≡[R] candidate stage

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem stage R

end

end
end VeriTile.Bench.Repairs.FastLayernorm.RoundedFP
