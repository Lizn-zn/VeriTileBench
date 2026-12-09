import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.fused_recurrent_hgrn.Proofs.Pair

/-! Public rounded-real FP equivalence for the HGRN forward-then-backward recurrence
and its stride-folded forward candidate over both complete grids.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FusedRecurrentHgrn.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- A placeholder scalar backend; only the memory layout and program ids are used. -/
private def anyOps : FusedRecurrentHgrn.Ops Ext := ⟨default, fun _ _ => default, fun _ _ => default⟩

/-- Every forward program, then every backward program. -/
def phases (forward backward : ComputeKernel) (BH D BDF BDB : Nat) : List KernelLaunch :=
  [.ofJobs forward ((IO.programs BH D BDF).map (IO.invocation anyOps forward)),
   .ofJobs backward ((IO.programs BH D BDB).map (IO.invocation anyOps backward))]

namespace IO.FP
/-- The inputs, gates, optional initial state and upstream gradients, and the
output, gradients and optional final state. -/
def io (BH T D BDF BDB : Nat) (U S V : Bool) : ProgramIO Ext Ext :=
  windows (IO.recurrentIO anyOps id BH T D BDF BDB U S V)

/-- The existing positive block sizes. -/
def admissible (BH T D BDF BDB : Nat) (U S V : Bool) (_xs : (io BH T D BDF BDB U S V).Inputs) : Prop :=
  0 < BDF ∧ 0 < BDB
end IO.FP

section
variable (BH T D BDF BDB : Nat) (U S V : Bool)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io BH T D BDF BDB U S V) (IO.FP.admissible BH T D BDF BDB U S V) where
  launches := fun _ => phases (fused_recurrent_hgrn_fwd_kernel T D BDF U S) (fused_recurrent_hgrn_bwd_kernel T D BDB U V)
    BH D BDF BDB
  outputPrecision := ((IO.FP.io BH T D BDF BDB U S V).outputs.map (·.dtype))

/-- The candidate folds the forward stride product; the backward pass is unchanged. -/
def candidate : RoundedKernelPair.Program (IO.FP.io BH T D BDF BDB U S V) (IO.FP.admissible BH T D BDF BDB U S V) where
  launches := fun _ => phases (fused_recurrent_hgrn_fwd_kernel_candidateKernel T D BDF U S)
    (fused_recurrent_hgrn_bwd_kernel T D BDB U V) BH D BDF BDB
  outputPrecision := ((IO.FP.io BH T D BDF BDB U S V).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original BH T D BDF BDB U S V ≡[R] candidate BH T D BDF BDB U S V

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem BH T D BDF BDB U S V R

end

end
end VeriTile.Bench.Repairs.FusedRecurrentHgrn.RoundedFP
