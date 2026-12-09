import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.geglu_tanh_triton.Proofs.RawNative
import bench.tritonbench_g.geglu_tanh_triton.IO

/-! Public rounded-real FP equivalence for the tanh-GEGLU forward or backward kernel
and its index-commuted candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.GegluTanhTriton.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid. -/
def jobs (backward : Bool) (count : Nat) : List (Invocation Ext) :=
  (List.range (Grid.grid count)).map (IO.launch Exact.back Bool.false backward count)

namespace IO.FP
/-- The A and B rows and, backward, the incoming gradient; the C row forward, or A
and B updated in place backward. -/
def io (backward : Bool) (count : Nat) : ProgramIO Ext Ext :=
  windows (IO.program Exact.back Bool.false backward count [] id id)

/-- No condition beyond the call shape. -/
def admissible (backward : Bool) (count : Nat) (_xs : (io backward count).Inputs) : Prop :=
  True
end IO.FP

section
variable (backward : Bool) (count : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io backward count) (IO.FP.admissible backward count) where
  launches := fun _ => [.ofJobs (source backward 128 count) (jobs backward count)]
  outputPrecision := ((IO.FP.io backward count).outputs.map (·.dtype))

/-- The candidate commutes a signed integer address product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io backward count) (IO.FP.admissible backward count) where
  launches := fun _ => [.ofJobs (indexCommutedSource backward 128 count) (jobs backward count)]
  outputPrecision := ((IO.FP.io backward count).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original backward count ≡[R] candidate backward count

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem backward count R

end

end
end VeriTile.Bench.Repairs.GegluTanhTriton.RoundedFP
