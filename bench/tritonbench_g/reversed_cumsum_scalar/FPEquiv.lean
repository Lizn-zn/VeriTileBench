import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.reversed_cumsum_scalar.Proofs.Support.FPPrograms
import bench.tritonbench_g.reversed_cumsum_scalar.IO

/-! Public rounded-real FP equivalence for one row program of the reversed scalar
cumsum kernel and its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ReversedCumsumScalar.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The strided row windows of the program in the existing Algorithm IO, stored with
the call's input and output dtypes. -/
def io (h : Call) (c : Config) (row : Fin (h.B*h.H)) : ProgramIO Ext Ext :=
  ofAlgorithmAt (Interface.io h c row).toAlgorithmMemoryIO (Interface.launch row).pids
    (fun _ => h.inputDType) (fun _ => h.outputDType)

/-- No condition on the inputs. -/
def admissible (h : Call) (c : Config) (row : Fin (h.B*h.H)) (_xs : (io h c row).Inputs) : Prop :=
  True
end IO.FP

section
variable (h : Call) (c : Config) (row : Fin (h.B*h.H))

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io h c row) (IO.FP.admissible h c row) where
  launches := fun _ => [.ofAlgorithm (Kernels.chunk_global_reversed_cumsum_scalar_kernel h c) [Interface.launch row]]
  outputPrecision := ((IO.FP.io h c row).outputs.map (·.dtype))

/-- The candidate commutes an integer index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io h c row) (IO.FP.admissible h c row) where
  launches := fun _ => [.ofAlgorithm (Kernels.chunk_global_reversed_cumsum_scalar_kernel_index_commutedKernel h c)
      [Interface.launch row]]
  outputPrecision := ((IO.FP.io h c row).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original h c row ≡[R] candidate h c row

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem h c row R

end

end
end VeriTile.Bench.Repairs.ReversedCumsumScalar.RoundedFP
