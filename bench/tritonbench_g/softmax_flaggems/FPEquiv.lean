import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.softmax_flaggems.Proofs.SourcePair
import bench.tritonbench_g.softmax_flaggems.IO

/-! Public rounded-real FP equivalence for the FlagGems softmax forward and backward
kernels and their address-commuted candidates over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open SoftmaxFlaggemsFiniteSeed
open VeriTile.Bench.TritonBenchG.SoftmaxFlaggems
open HostGrid
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The selected source: forward or backward, original or address candidate. -/
def sourceOf (backward candidate : Bool) (P G Y : RegionName) (d : Dimensions)
    (c : LaunchConfig) : ComputeKernel :=
  match backward, candidate with
  | Bool.false, Bool.false => (SourcePair.forwardOriginal P Y d c).1
  | Bool.false, Bool.true => (SourcePair.forwardAddressCommuted P Y d c).1
  | Bool.true, Bool.false => (SourcePair.backwardOriginal P G Y d c).1
  | Bool.true, Bool.true => (SourcePair.backwardAddressCommuted P G Y d c).1

/-- Every program of the selected complete grid. -/
def jobs (backward : Bool) (P G Y : RegionName) (d : Dimensions) (c : LaunchConfig) :
    List (Invocation Ext) :=
  match backward with
  | Bool.false => Interface.forwardJobs Exact.back P Y d c
  | Bool.true => Interface.backwardJobs Exact.back P G Y d c

namespace IO.FP
/-- Forward: the X tensor (region `P`); backward: the saved output `P` and the
gradient `G`. The Y tensor is the output. -/
def io (backward : Bool) (P G Y : RegionName) (d : Dimensions) (_c : LaunchConfig) : ProgramIO Ext Ext :=
  match backward with
  | Bool.false => ofMemory (Interface.layout Ext [P] Y (Interface.count d))
  | Bool.true => ofMemory (Interface.layout Ext [P, G] Y (Interface.count d))

/-- No condition: the old theorems hold for all regions, dimensions and configurations. -/
def admissible (backward : Bool) (P G Y : RegionName) (d : Dimensions) (c : LaunchConfig) (_xs : (io backward P G Y d c).Inputs) : Prop :=
  True
end IO.FP

section
variable (backward : Bool) (P G Y : RegionName) (d : Dimensions) (c : LaunchConfig)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io backward P G Y d c) (IO.FP.admissible backward P G Y d c) where
  launches := fun _ => [.ofInvocations (sourceOf backward Bool.false P G Y d c) (jobs backward P G Y d c)]
  outputPrecision := ((IO.FP.io backward P G Y d c).outputs.map (·.dtype))

/-- The candidate changes only signed integer address multiplication. -/
def candidate : RoundedKernelPair.Program (IO.FP.io backward P G Y d c) (IO.FP.admissible backward P G Y d c) where
  launches := fun _ => [.ofInvocations (sourceOf backward Bool.true P G Y d c) (jobs backward P G Y d c)]
  outputPrecision := ((IO.FP.io backward P G Y d c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original backward P G Y d c ≡[R] candidate backward P G Y d c

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem backward P G Y d c R

end

end
end VeriTile.Bench.Repairs.SoftmaxFlaggemsFiniteSeedV2.RoundedFP
