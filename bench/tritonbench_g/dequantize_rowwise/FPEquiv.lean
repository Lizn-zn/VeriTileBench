import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.dequantize_rowwise.Proofs.FPExecution
import bench.tritonbench_g.dequantize_rowwise.IO

/-! Public rounded-real FP equivalence for one row program of the row-wise dequantization
kernel and its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.DequantizeRowwise.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The program's masked INT8 row, its FP32 row scale and its masked FP16 output row (the
existing single-kernel IO). -/
def io (p : Parameters) (pid : Nat) : ProgramIO Ext Ext :=
  ofAlgorithmAt (ukernelWindows (dequantizeIO p).toU) (axis0 pid) (fun _ => .fp32) (fun _ => .fp16)

/-- No condition on the inputs. -/
def admissible (p : Parameters) (pid : Nat) (_xs : (io p pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (p : Parameters) (pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p pid) (IO.FP.admissible p pid) where
  launches := fun _ => [.at (kernel p) pid]
  outputPrecision := ((IO.FP.io p pid).outputs.map (·.dtype))

/-- The candidate commutes an integer index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p pid) (IO.FP.admissible p pid) where
  launches := fun _ => [.at (indexCommutedKernel p) pid]
  outputPrecision := ((IO.FP.io p pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p pid ≡[R] candidate p pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p pid R

end

end
end VeriTile.Bench.Repairs.DequantizeRowwise.RoundedFP
