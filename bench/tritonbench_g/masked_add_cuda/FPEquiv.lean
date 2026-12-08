import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.masked_add_cuda.Proofs.KernelNativeResults
import bench.tritonbench_g.masked_add_cuda.IO

/-! Public rounded-real FP equivalence for one block program of the masked in-place addition
kernel and its addition-order candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MaskedAddCuda.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.MaskedAddCuda
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The program's FP32 grad and data blocks, its signed veto block and its in-place grad
output, written only where the veto is zero (the existing single-kernel IO). -/
def io (storage : MaskStorage) (n : Nat) (alpha : ℝ) (pid : Nat) : ProgramIO Ext Ext :=
  ofAlgorithmAt (ukernelWindows (RealIO.io storage n alpha)) (axis0 pid)
    (fun _ => .fp32) (fun _ => .fp32)

/-- No condition on the inputs. -/
def admissible (storage : MaskStorage) (n : Nat) (alpha : ℝ) (pid : Nat) (_xs : (io storage n alpha pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (storage : MaskStorage) (n : Nat) (alpha : ℝ) (pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io storage n alpha pid) (IO.FP.admissible storage n alpha pid) where
  launches := fun _ => [.at (masked_add_kernel storage "grad" "data" "mask" n alpha) pid]
  outputPrecision := ((IO.FP.io storage n alpha pid).outputs.map (·.dtype))

/-- The candidate adds the scaled data on the other side. -/
def candidate : RoundedKernelPair.Program (IO.FP.io storage n alpha pid) (IO.FP.admissible storage n alpha pid) where
  launches := fun _ => [.at (commuted_masked_addKernel storage "grad" "data" "mask" n alpha) pid]
  outputPrecision := ((IO.FP.io storage n alpha pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original storage n alpha pid ≡[R] candidate storage n alpha pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem storage n alpha pid R

end

end
end VeriTile.Bench.Repairs.MaskedAddCuda.RoundedFP
