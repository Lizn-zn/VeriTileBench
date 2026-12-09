import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.apply_penalty.IO

/-! Public rounded-real FP equivalence for the penalty kernel and its
reciprocal candidate, for one program at an arbitrary program id.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ApplyPenalty.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.ApplyPenalty
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The public windows of one program: three FP32 penalties, the cumsum
slots, the active ids/counts and the gathered logits, written back in place. -/
def io (stride B pid : Nat) : ProgramIO Ext Ext :=
  windows (PublicIO.io Exact.back stride B pid)

/-- No discrete input condition beyond the shapes. -/
def admissible (stride B pid : Nat) (_vals : (io stride B pid).Inputs) : Prop :=
  True
end IO.FP

section
variable (stride B pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io stride B pid) (IO.FP.admissible stride B pid) where
  launches := fun _ => [.at (Rewrite.originalSource stride B) pid]
  outputPrecision := [.real]

/-- The candidate multiplies by the reciprocal of the repetition penalty. -/
def candidate : RoundedKernelPair.Program (IO.FP.io stride B pid) (IO.FP.admissible stride B pid) where
  launches := fun _ => [.at (Rewrite.reciprocalSource stride B) pid]
  outputPrecision := [.real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original stride B pid ≡[R] candidate stride B pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem stride B pid R

end

end
end VeriTile.Bench.Repairs.ApplyPenalty.RoundedFP
