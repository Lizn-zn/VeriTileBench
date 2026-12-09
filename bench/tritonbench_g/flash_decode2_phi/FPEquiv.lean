import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.flash_decode2_phi.Proofs.Support.PairIO

/-! Public rounded-real FP equivalence for the Phi flash-decoding stage-2 kernel
and its shared-base candidate over the complete batch × head grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FlashDecode2PhiBlockChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open FlashDecode2
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete batch × head grid. -/
def jobs (g : PhiIO.Geometry) : List (Invocation Ext) :=
  PhiIO.schedule Exact.back g (List.range (g.B * g.H))

namespace IO.FP
/-- The split log-sum-exp values, the split partial outputs and the signed batch
lengths, and the combined output rows. -/
def io (g : PhiIO.Geometry) : ProgramIO Ext Ext :=
  windows (PhiIO.decodeIO Exact.back g [] id id)

/-- The existing conditions: the head dimension fits its block, and the length domain. -/
def admissible (g : PhiIO.Geometry) (xs : (io g).Inputs) : Prop :=
  g.D ≤ g.BD ∧ PhiIO.Fits g xs
end IO.FP

section
variable (g : PhiIO.Geometry)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io g) (IO.FP.admissible g) where
  launches := fun _ => [.ofJobs (Phi._fwd_kernel_flash_decode_stage2Kernel g.H g.S g.D g.Q g.BD) (jobs g)]
  outputPrecision := ((IO.FP.io g).outputs.map (·.dtype))

/-- The candidate shares the split base offset. -/
def candidate : RoundedKernelPair.Program (IO.FP.io g) (IO.FP.admissible g) where
  launches := fun _ => [.ofJobs (Candidates.Phi._fwd_kernel_flash_decode_stage2_shared_baseKernel
    g.H g.S g.D g.Q g.BD) (jobs g)]
  outputPrecision := ((IO.FP.io g).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original g ≡[R] candidate g

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem g R

end

end
end VeriTile.Bench.Repairs.FlashDecode2PhiBlockChecked.RoundedFP
