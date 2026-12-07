import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.rms_norm_triton.Proofs.Pair

/-! Public rounded-real FP equivalence for the RMSNorm kernel and its
index-commuted candidate over the complete row grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RmsNormTriton.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.RmsNormTriton
open Whole
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every row program, with the runtime `eps` argument. -/
def jobs (c : Layout) (eps : Ext) : List (Invocation Ext) :=
  (List.range c.M).map fun pid => KernelSafety.invocation Exact.back c 0 pid eps

namespace IO.FP
/-- The X rows and weight, and the Y rows. -/
def io (c : Layout) : ProgramIO Ext Ext :=
  windows (GridPublic.io Exact.back id (fun _ => id) c 0 [] default)

/-- The existing conditions: Y is separate from X and W. -/
def admissible (c : Layout) (_xs : (io c).Inputs) : Prop :=
  c.X ≠ c.Y ∧ c.W ≠ c.Y
end IO.FP

section
variable (c : Layout) (eps : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [.ofInvocations (ActualRow.source c) (jobs c eps)]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

/-- The candidate commutes the integer X/Y row-base products. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [.ofInvocations (runtimeCandidate c.Y c.X c.W c.N c.B) (jobs c eps)]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c eps ≡[R] candidate c eps

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c eps R

end

end
end VeriTile.Bench.Repairs.RmsNormTriton.RoundedFP
