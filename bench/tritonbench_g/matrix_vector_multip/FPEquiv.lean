import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.matrix_vector_multip.Proofs.GridPair

/-! Public rounded-real FP equivalence for the matrix-vector product and its
explicit-FMA candidate over the complete row-block grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MatrixVectorMultip.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelSource
open VeriTile.Bench.TritonBenchG.MatrixVectorMultip
open WholeNative
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The row-major `N × M` matrix and the `M` vector, and the `N` output entries. -/
def io (N M _BN _BM : Nat) : ProgramIO Ext Ext :=
  { inputs := IO.channels N M
    outputs := [⟨.real, [N], "C"⟩]
    buffers := ["A", "B", "C"]
    scratch := []
    read := IO.inputRead N M
    inputMask := fun _ _ _ => True
    write := Fin.cases (fun _ j => j.1.val) (fun i => i.elim0)
    outputMask := fun _ _ _ => True
    scratchWrite := fun i => i.elim0
    scratchMask := fun i => i.elim0
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- The existing source bounds and positive block sizes. -/
def admissible (N M _BN _BM : Nat) (_xs : (io N M _BN _BM).Inputs) : Prop :=
  SourceBounds N M _BN _BM ∧ 0 < _BN ∧ 0 < _BM
end IO.FP

section
variable (N M BN BM : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io N M BN BM) (IO.FP.admissible N M BN BM) where
  launches := fun _ => [.grid (Kernels.source N M BN BM) ((N + BN - 1) / BN)]
  outputPrecision := ((IO.FP.io N M BN BM).outputs.map (·.dtype))

/-- The candidate writes the multiply-add as an explicit FMA. -/
def candidate : RoundedKernelPair.Program (IO.FP.io N M BN BM) (IO.FP.admissible N M BN BM) where
  launches := fun _ => [.grid (Kernels.explicitFMA N M BN BM) ((N + BN - 1) / BN)]
  outputPrecision := ((IO.FP.io N M BN BM).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original N M BN BM ≡[R] candidate N M BN BM

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem N M BN BM R

end

end
end VeriTile.Bench.Repairs.MatrixVectorMultip.RoundedFP
