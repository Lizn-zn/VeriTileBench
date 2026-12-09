import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.softmax_reducev.Proofs.AddressIO

/-! Public rounded-real FP equivalence for the softmax-weighted value reduction and
its early-address candidate over the complete batch × head grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open PublicIO
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete batch × head grid. -/
def jobs (c : Host.Call) : List (Invocation Ext) :=
  (Host.workset c).map (PublicIO.invocation Exact.back c)

namespace IO.FP
/-- Signed lengths and starts, the token locations, the gathered logits and values,
and the reduced outputs. -/
def io (c : Host.Call) (counts : Fin c.batch → Nat) : ProgramIO Ext Ext :=
  ofMemory (memory Ext c counts)

/-- The existing condition: the signed lengths match `counts` and starts are nonnegative. -/
def admissible (c : Host.Call) (counts : Fin c.batch → Nat) (xs : (io c counts).Inputs) : Prop :=
  LengthsMatch xs
end IO.FP

section
variable (c : Host.Call) (counts : Fin c.batch → Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c counts) (IO.FP.admissible c counts) where
  launches := fun _ => [.ofJobs (FPValue.source (Host.parameters c)) (jobs c)]
  outputPrecision := ((IO.FP.io c counts).outputs.map (·.dtype))

/-- The candidate computes the value address early. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c counts) (IO.FP.admissible c counts) where
  launches := fun _ => [.ofJobs (EarlyAddress.source (Host.parameters c)) (jobs c)]
  outputPrecision := ((IO.FP.io c counts).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c counts ≡[R] candidate c counts

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c counts R

end

end
end VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.RoundedFP
