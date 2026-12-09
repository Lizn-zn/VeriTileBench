import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.isfinite_kernel.Proofs.EquivIO

/-! Public rounded-real FP equivalence for one program of the isfinite classifier and
its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.IsfiniteKernel.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- A placeholder classifier; only the memory layout and program ids are used. -/
private def anyClassify : Ext → Bool := fun _ => Bool.false

namespace IO.FP
/-- The input tile of program `pid` and its boolean classification tile. -/
def io (precision : Precision) (input output : View) (n B pid : Nat) : ProgramIO Ext Ext :=
  windows (classificationIO precision anyClassify input output n B pid)

/-- No condition beyond the call. -/
def admissible (precision : Precision) (input output : View) (n B pid : Nat) (_xs : (io precision input output n B pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (precision : Precision) (input output : View) (n B pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io precision input output n B pid) (IO.FP.admissible precision input output n B pid) where
  launches := fun _ => [.at (source precision input output n B) pid]
  outputPrecision := ((IO.FP.io precision input output n B pid).outputs.map (·.dtype))

/-- The candidate commutes the integer index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io precision input output n B pid) (IO.FP.admissible precision input output n B pid) where
  launches := fun _ => [.at (indexCommuted precision input output n B) pid]
  outputPrecision := ((IO.FP.io precision input output n B pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original precision input output n B pid ≡[R] candidate precision input output n B pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem precision input output n B pid R

end

end
end VeriTile.Bench.Repairs.IsfiniteKernel.RoundedFP
