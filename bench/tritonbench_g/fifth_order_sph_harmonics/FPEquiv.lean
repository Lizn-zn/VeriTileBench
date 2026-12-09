import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.fifth_order_sph_harmonics.Proofs.Support.PairIO

/-! Public rounded-real FP equivalence for the fifth-order spherical-harmonics
forward and backward kernels and their candidates over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FifthOrderSphHarmonics.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open HarmonicIO
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- Forward: the coordinates and the eleven harmonics of each row. Backward: the
coordinates and harmonic gradients and the coordinate gradients. -/
def io (d : Grid.Direction) (p : Parameters) : ProgramIO Ext Ext :=
  match d with
  | .forward => windows (forwardIO Exact.back p)
  | .backward => windows (backwardIO Exact.back p)

/-- The existing condition: the eleven output columns fit in the output row. -/
def admissible (d : Grid.Direction) (p : Parameters) (_xs : (io d p).Inputs) : Prop :=
  p.columnOffset + 11 ≤ p.outputWidth
end IO.FP

section
variable (d : Grid.Direction) (p : Parameters)

/-- The source of the selected direction over the complete grid. -/
def original : RoundedKernelPair.Program (IO.FP.io d p) (IO.FP.admissible d p) where
  launches := fun _ => [.ofJobs (SourcePair.original d p) (launches Exact.back d p)]
  outputPrecision := ((IO.FP.io d p).outputs.map (·.dtype))

/-- The candidate of the selected direction. -/
def candidate : RoundedKernelPair.Program (IO.FP.io d p) (IO.FP.admissible d p) where
  launches := fun _ => [.ofJobs (SourcePair.candidate d p) (launches Exact.back d p)]
  outputPrecision := ((IO.FP.io d p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original d p ≡[R] candidate d p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem d p R

end

end
end VeriTile.Bench.Repairs.FifthOrderSphHarmonics.RoundedFP
