import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.reversed_cumsum.Proofs.FPPrograms
import bench.tritonbench_g.reversed_cumsum.IO

/-! Public rounded-real FP equivalence for one program of the reversed chunk cumsum
kernel and its compare-right candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ReversedCumsum.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The windows of the program in the existing Algorithm IO, stored with the call's
input and output dtypes. -/
def io (h : Call) (c : Config) (program : Geometry.Program h) : ProgramIO Ext Ext :=
  ofAlgorithmAt (Interface.io h c program).toAlgorithmMemoryIO (Interface.launch program).pids
    (fun _ => h.inputDType) (fun _ => h.outputDType)

/-- No condition on the inputs. -/
def admissible (h : Call) (c : Config) (program : Geometry.Program h) (_xs : (io h c program).Inputs) : Prop :=
  True
end IO.FP

section
variable (h : Call) (c : Config) (program : Geometry.Program h)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io h c program) (IO.FP.admissible h c program) where
  launches := fun _ => [.ofAlgorithm (Kernels.chunk_global_reversed_cumsum_vector_kernel h c) [Interface.launch program]]
  outputPrecision := ((IO.FP.io h c program).outputs.map (·.dtype))

/-- The candidate writes the triangular comparison with its sides exchanged. -/
def candidate : RoundedKernelPair.Program (IO.FP.io h c program) (IO.FP.admissible h c program) where
  launches := fun _ => [.ofAlgorithm (Kernels.chunk_global_reversed_cumsum_vector_kernel_compare_rightKernel h c)
      [Interface.launch program]]
  outputPrecision := ((IO.FP.io h c program).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original h c program ≡[R] candidate h c program

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem h c program R

end

end
end VeriTile.Bench.Repairs.ReversedCumsum.RoundedFP
