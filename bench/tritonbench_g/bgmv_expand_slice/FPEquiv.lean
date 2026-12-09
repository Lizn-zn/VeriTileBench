import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.bgmv_expand_slice.Proofs.PairIO

/-! Public rounded-real FP equivalence for the signed-index sliced BGMV expand
kernel and its output-first candidate over every batch/output-row program.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked
open Direct
open Direct.FPValues
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- A placeholder reduction backend; only the schedule's program ids are used. -/
private def anyReduction : Reduction Ext := ⟨fun _ _ _ _ _ _ _ => defaultValue _⟩

/-- The source call's programs, launched together. -/
def jobs (h : Call) (xs : PublicIO.Inputs Ext h) : List (Invocation Ext) :=
  (PublicIO.sourceIO Exact.back anyReduction id h).schedule xs

namespace IO.FP
/-- Activations, gathered FP16 weights, the optional previous output and signed
adapter indices; the output slice of `Y`. -/
def io (h : Call) : ProgramIO Ext Ext :=
  windows (PublicIO.sourceIO Exact.back anyReduction id h)

/-- The existing condition: every adapter index is `-1` or nonnegative. -/
def admissible (h : Call) (xs : (io h).Inputs) : Prop :=
  PublicIO.Valid xs
end IO.FP

section
variable (h : Call)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io h) (IO.FP.admissible h) where
  launches := fun xs => [.ofJobs (Surface.source h) (jobs h xs)]
  outputPrecision := ((IO.FP.io h).outputs.map (·.dtype))

/-- The candidate writes the output-first form. -/
def candidate : RoundedKernelPair.Program (IO.FP.io h) (IO.FP.admissible h) where
  launches := fun xs => [.ofJobs (Kernels.outputFirst h) (jobs h xs)]
  outputPrecision := ((IO.FP.io h).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original h ≡[R] candidate h

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem h R

end

end
end VeriTile.Bench.Repairs.BgmvExpandSlicePhysicalTileChecked.RoundedFP
