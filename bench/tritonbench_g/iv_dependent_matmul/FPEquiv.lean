import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.iv_dependent_matmul.Proofs.ScheduleEquivalence

/-! Public rounded-real FP equivalence for the live-carry matrix product under two of
its pointer-stage schedules over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open TritonBenchG.IvDependentMatmul
open FPValue
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid of the live-carry kernel with pointer
schedule `s`. -/
def launch (g : Kernel.Geometry) (s : Kernels.Schedule) : KernelLaunch :=
  .grid (Kernel.quotation s .accumulator g.request.parameters) (Whole.programs g.request)

namespace IO.FP
/-- The A and B matrices and the FP32 output matrix. -/
def io (g : Kernel.Geometry) (_schedule : Kernels.Schedule) : ProgramIO Ext Ext :=
  windows (IO.matmulIO Exact.back .accumulator g)

/-- The existing layout and 64-bit launch conditions, and a schedule other than
the call's. -/
def admissible (g : Kernel.Geometry) (schedule : Kernels.Schedule) (_xs : (io g schedule).Inputs) : Prop :=
  Nonempty (IO.Layout g) ∧ IvDependentMatmul.Index64.Launchable g.request ∧ schedule ≠ g.schedule
end IO.FP

section
variable (g : Kernel.Geometry) (schedule : Kernels.Schedule)

/-- The live-carry kernel with the call's pointer schedule. -/
def original : RoundedKernelPair.Program (IO.FP.io g schedule) (IO.FP.admissible g schedule) where
  launches := fun _ => [launch g g.schedule]
  outputPrecision := ((IO.FP.io g schedule).outputs.map (·.dtype))

/-- The same kernel with another pointer schedule. -/
def candidate : RoundedKernelPair.Program (IO.FP.io g schedule) (IO.FP.admissible g schedule) where
  launches := fun _ => [launch g schedule]
  outputPrecision := ((IO.FP.io g schedule).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original g schedule ≡[R] candidate g schedule

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem g schedule R

end

end
end VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
