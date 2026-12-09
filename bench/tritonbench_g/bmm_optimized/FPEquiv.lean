import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.bmm_optimized.Proofs.PairIO

/-! Public rounded-real FP equivalence for the grouped batched matrix product and
its shared quotient/remainder candidate over the complete three-axis grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open BmmOptimized
open VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- A placeholder scalar backend; only the schedule's program ids are used. -/
private def anyScalar : Scalar Ext := ⟨default, fun _ _ _ => default⟩

/-- The batched matrix product interface, launching every program of the grid. -/
def sourceIO (s : Shape) (c : Config) :=
  Interface.io s c anyScalar Exact.back (programs s c)

namespace IO.FP
/-- The flattened `A` and `B` batches and the flattened output `O`. -/
def io (s : Shape) (c : Config) : ProgramIO Ext Ext :=
  windows (sourceIO s c)

/-- No discrete input condition beyond the shapes. -/
def admissible (s : Shape) (c : Config) (_xs : (io s c).Inputs) : Prop :=
  True
end IO.FP

section
variable (s : Shape) (c : Config)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io s c) (IO.FP.admissible s c) where
  launches := fun xs => [.ofJobs (Source.kernel (Source.parameters s c)) ((sourceIO s c).schedule xs)]
  outputPrecision := ((IO.FP.io s c).outputs.map (·.dtype))

/-- The candidate computes the group quotient once and reuses it for the remainder. -/
def candidate : RoundedKernelPair.Program (IO.FP.io s c) (IO.FP.admissible s c) where
  launches := fun xs => [.ofJobs (Source.quotientRemainder (Source.parameters s c)) ((sourceIO s c).schedule xs)]
  outputPrecision := ((IO.FP.io s c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original s c ≡[R] candidate s c

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem s c R

end

end
end VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
