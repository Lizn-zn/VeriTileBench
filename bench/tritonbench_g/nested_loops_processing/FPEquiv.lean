import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.nested_loops_processing.Proofs.Pair

/-! Public rounded-real FP equivalence for the nested-loop integer kernel and its
index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.NestedLoopsProcessing.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The int32 input and output allocations, and the output. -/
def io (rows cols : Nat) : ProgramIO Ext Ext :=
  windows (IO.nestedIO Exact.back Bool.false rows cols)

/-- The existing conditions: a nonempty array and the constructor's initial data. -/
def admissible (rows cols : Nat) (xs : (io rows cols).Inputs) : Prop :=
  0 < rows * cols ∧ IO.initialized rows cols xs
end IO.FP

section
variable (rows cols : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io rows cols) (IO.FP.admissible rows cols) where
  launches := fun _ => KernelLaunch.each [IO.invocation Exact.back Bool.false rows cols]
  outputPrecision := ((IO.FP.io rows cols).outputs.map (·.dtype))

/-- The candidate commutes the initial integer multiplication. -/
def candidate : RoundedKernelPair.Program (IO.FP.io rows cols) (IO.FP.admissible rows cols) where
  launches := fun _ => KernelLaunch.each [IO.invocation Exact.back Bool.true rows cols]
  outputPrecision := ((IO.FP.io rows cols).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original rows cols ≡[R] candidate rows cols

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem rows cols R

end

end
end VeriTile.Bench.Repairs.NestedLoopsProcessing.RoundedFP
