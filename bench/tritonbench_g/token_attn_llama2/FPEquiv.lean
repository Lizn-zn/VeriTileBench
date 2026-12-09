import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.token_attn_llama2.Proofs.ReuseEquivalence

/-! Public rounded-real FP equivalence for the Llama2 token-attention score kernel
and its block-origin-reuse candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.TokenAttnLlama2GridAxesChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Whole
open KernelNative
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid, with the host's scale. -/
def jobs (c : Call) : List (Invocation Ext) :=
  (programs c.grid).map (Interface.invocation (fun _ => Exact.back) c (hostScale c.dim))

namespace IO.FP
/-- The query and key tensors, signed lengths, starts and token locations, and the
masked score rows. -/
def io (c : Call) (m : Metadata c) : ProgramIO Ext Ext :=
  windows (Interface.symbolicIO (fun _ => Exact.back) c m (hostScale c.dim) [])

/-- The existing call condition and the metadata values. -/
def admissible (c : Call) (m : Metadata c) (xs : (io c m).Inputs) : Prop :=
  Valid c m ∧ Interface.MetadataValues c m xs
end IO.FP

section
variable (c : Call) (m : Metadata c)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c m) (IO.FP.admissible c m) where
  launches := fun _ => [.ofJobs (source (c.parameters (hostScale c.dim))) (jobs c)]
  outputPrecision := ((IO.FP.io c m).outputs.map (·.dtype))

/-- The candidate reuses the block origin. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c m) (IO.FP.admissible c m) where
  launches := fun _ => [.ofJobs (reuseSource (c.parameters (hostScale c.dim))) (jobs c)]
  outputPrecision := ((IO.FP.io c m).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c m ≡[R] candidate c m

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c m R

end

end
end VeriTile.Bench.Repairs.TokenAttnLlama2GridAxesChecked.RoundedFP
