import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.swiglu_triton.Proofs.IndexEquivalence
import bench.tritonbench_g.swiglu_triton.IO

/-! Public rounded-real FP equivalence for one row program of the SwiGLU forward and
backward kernels and their index-commuted candidates.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.SwigluTriton.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The A, B and DC rows of program `row`, and the C row (forward) or the A/B
rows it overwrites (backward). -/
def io (backward : Bool) (block cols row : Nat) : ProgramIO Ext Ext :=
  windows (PublicIO.io Exact.back id id backward block cols row)

/-- No condition: the old theorems hold for all sizes. -/
def admissible (backward : Bool) (block cols row : Nat) (_xs : (io backward block cols row).Inputs) : Prop :=
  True
end IO.FP

section
variable (backward : Bool) (block cols row : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io backward block cols row) (IO.FP.admissible backward block cols row) where
  launches := fun _ => [.at (directSource backward block cols) row]
  outputPrecision := ((IO.FP.io backward block cols row).outputs.map (·.dtype))

/-- The candidate commutes an integer index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io backward block cols row) (IO.FP.admissible backward block cols row) where
  launches := fun _ => [.at (directIndexCommutedSource backward block cols) row]
  outputPrecision := ((IO.FP.io backward block cols row).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original backward block cols row ≡[R] candidate backward block cols row

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem backward block cols row R

end

end
end VeriTile.Bench.Repairs.SwigluTriton.RoundedFP
