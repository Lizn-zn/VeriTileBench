import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.mean_reduction.Proofs.NativeIO

/-! Public rounded-real FP equivalence for the row-mean kernel and its index-commuted
candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MeanReduction.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open MeanIO
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The compressed input matrix and the mean of each row. -/
def io (M N : Nat) : ProgramIO Ext Ext :=
  ofMemory (memory (α := Ext) M N)

/-- No condition: the old theorem holds for all sizes. -/
def admissible (M N : Nat) (_xs : (io M N).Inputs) : Prop :=
  True
end IO.FP

section
variable (M N : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io M N) (IO.FP.admissible M N) where
  launches := fun _ => [.ofInvocations (kernel M N)
      ((List.range (gridSize M)).map (invocation (fun _ => Exact.back) Bool.false M N))]
  outputPrecision := ((IO.FP.io M N).outputs.map (·.dtype))

/-- The candidate commutes the integer PID multiplication. -/
def candidate : RoundedKernelPair.Program (IO.FP.io M N) (IO.FP.admissible M N) where
  launches := fun _ => [.ofInvocations (indexCommutedKernel M N)
      ((List.range (gridSize M)).map (invocation (fun _ => Exact.back) Bool.true M N))]
  outputPrecision := ((IO.FP.io M N).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original M N ≡[R] candidate M N

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem M N R

end

end
end VeriTile.Bench.Repairs.MeanReduction.RoundedFP
