import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.matrix_reduction.IO

/-! Public rounded-real FP equivalence for the row-maximum reduction and its
affine-address candidate, in FP16 or FP32 storage.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.TritonBenchG.MatrixReduction.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open TypedSource
open FPCorrect
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The `M × N` input matrix and the `M` row maxima in the selected storage. -/
def io (storage : Storage) (M N : Nat) : ProgramIO Ext Ext :=
  windows (matrixReductionNativeIO Exact.back storage M N)

/-- The existing condition: nonempty rows. -/
def admissible (storage : Storage) (M N : Nat) (_xs : (io storage M N).Inputs) : Prop :=
  0 < N
end IO.FP

section
variable (storage : Storage) (M N : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io storage M N) (IO.FP.admissible storage M N) where
  launches := fun _ => [.grid (TypedSource.kernel storage "x" "out" N 1 1 M N) 1]
  outputPrecision := ((IO.FP.io storage M N).outputs.map (·.dtype))

/-- The candidate loads with direct affine addresses. -/
def candidate : RoundedKernelPair.Program (IO.FP.io storage M N) (IO.FP.admissible storage M N) where
  launches := fun _ => [.grid (TypedSource.candidateKernel storage "x" "out" N 1 1 M N) 1]
  outputPrecision := ((IO.FP.io storage M N).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original storage M N ≡[R] candidate storage M N

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem storage M N R

end

end
end VeriTile.Bench.TritonBenchG.MatrixReduction.RoundedFP
