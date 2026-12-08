import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.diag_ssm_triton.Proofs.FPInterface
import bench.tritonbench_g.diag_ssm_triton.IO

/-! Public rounded-real FP equivalence for one column-block program of the four diagonal-SSM
kernels (forward and backward, real and complex) and their index-commuted candidates.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.DiagSsmTriton.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.DiagSsmTriton
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The forward or backward kernel, real or complex, with its layout. -/
inductive Stage where
  | forward (complex : Bool) (p : ForwardLayout)
  | backward (complex : Bool) (p : BackwardLayout)

namespace IO.FP
/-- The program's windows in the existing single-kernel IO of the selected kernel, stored in
FP32 (complex values as two FP32 components). -/
def io (s : Stage) (length pid : Nat) : ProgramIO Ext Ext :=
  match s with
  | .forward complex p =>
      ofAlgorithmAt (ukernelWindows (Interface.forwardIO complex p length)) (axis0 pid)
        (fun _ => .fp32) (fun _ => .fp32)
  | .backward complex p =>
      ofAlgorithmAt (ukernelWindows (Interface.backwardIO complex p length)) (axis0 pid)
        (fun _ => .fp32) (fun _ => .fp32)

/-- No condition on the inputs. -/
def admissible (s : Stage) (length pid : Nat) (_xs : (io s length pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (s : Stage) (length pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io s length pid) (IO.FP.admissible s length pid) where
  launches := fun _ => match s with
    | .forward complex p => [.at (if complex then
        Kernels.complexForwardTyped p.s p.x p.y p.l length p.batch p.dim p.B
      else Kernels.forwardTyped p.s p.x p.l p.y length p.batch p.dim p.B) pid]
    | .backward complex p => [.at (if complex then
        Kernels.complexBackwardTyped p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B
      else Kernels.backwardTyped p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B) pid]
  outputPrecision := ((IO.FP.io s length pid).outputs.map (·.dtype))

/-- The candidate writes the column index as `block * pid`. -/
def candidate : RoundedKernelPair.Program (IO.FP.io s length pid) (IO.FP.admissible s length pid) where
  launches := fun _ => match s with
    | .forward complex p => [.at (if complex then
        Kernels.complexForwardIndexCommuted p.s p.x p.y p.l length p.batch p.dim p.B
      else Kernels.forwardIndexCommuted p.s p.x p.l p.y length p.batch p.dim p.B) pid]
    | .backward complex p => [.at (if complex then
        Kernels.complexBackwardIndexCommuted p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B
      else Kernels.backwardIndexCommuted p.s p.l p.y p.gs p.gx p.gl p.gy length p.batch p.dim p.B) pid]
  outputPrecision := ((IO.FP.io s length pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original s length pid ≡[R] candidate s length pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem s length pid R

end

end
end VeriTile.Bench.Repairs.DiagSsmTriton.RoundedFP
