import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.mul_exponent_compensator.Proofs.Support.PairIO

/-! Public rounded-real FP equivalence for the contiguous exponent-compensation
scaling kernel and its scalar-left candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MulExponentCompensator.Contiguous.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Interface
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid. -/
def jobs (src dst : RegionName) (n B : Nat) : List (Invocation Ext) :=
  (List.range (grid n B)).map (Interface.invocation Exact.back src dst n B)

namespace IO.FP
/-- The `n` FP32 source values and the `n` scaled outputs. -/
def io (src dst : RegionName) (n B : Nat) : ProgramIO Ext Ext :=
  windows (Interface.io Exact.back src dst n B [])

/-- The existing condition: a positive block. -/
def admissible (src dst : RegionName) (n B : Nat) (_xs : (io src dst n B).Inputs) : Prop :=
  0 < B
end IO.FP

section
variable (src dst : RegionName) (n B : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io src dst n B) (IO.FP.admissible src dst n B) where
  launches := fun _ => [.ofJobs (candidateKernel src dst n B) (jobs src dst n B)]
  outputPrecision := ((IO.FP.io src dst n B).outputs.map (·.dtype))

/-- The candidate multiplies with the scalar on the left. -/
def candidate : RoundedKernelPair.Program (IO.FP.io src dst n B) (IO.FP.admissible src dst n B) where
  launches := fun _ => [.ofJobs (scalarLeftKernel src dst n B) (jobs src dst n B)]
  outputPrecision := ((IO.FP.io src dst n B).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original src dst n B ≡[R] candidate src dst n B

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem src dst n B R

end

end
end VeriTile.Bench.Repairs.MulExponentCompensator.Contiguous.RoundedFP
