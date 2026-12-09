import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.var_len_copy.Proofs.KernelFPResults
import bench.tritonbench_g.var_len_copy.IO

/-! Public rounded-real FP equivalence for one segment program of the variable-length copy
kernel and its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.VarLenCopy.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The program's signed length, old-start and new-start metadata, the FP32 source segment
and the FP32 destination segment (the existing single-kernel IO). -/
def io (a : Segment) (pid : Nat) : ProgramIO Ext Ext :=
  ofAlgorithmAt (ukernelWindows (PublicIO.io a)) (axis0 pid) (fun _ => .fp32) (fun _ => .fp32)

/-- The existing metadata domain: the program's length and, for a nonempty segment, its
starts match the segment. -/
def admissible (a : Segment) (pid : Nat) (xs : (io a pid).Inputs) : Prop :=
  PublicIO.metadataDomain a
    (Algorithm.ctx (ukernelWindows (PublicIO.io a)) 1 (fun _ => .fp32) xs 0)
end IO.FP

section
variable (a : Segment) (pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io a pid) (IO.FP.admissible a pid) where
  launches := fun _ => [.at Source.originalKernel pid]
  outputPrecision := ((IO.FP.io a pid).outputs.map (·.dtype))

/-- The candidate commutes an integer index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io a pid) (IO.FP.admissible a pid) where
  launches := fun _ => [.at Source.commutedKernel pid]
  outputPrecision := ((IO.FP.io a pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original a pid ≡[R] candidate a pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem a pid R

end

end
end VeriTile.Bench.Repairs.VarLenCopy.RoundedFP
