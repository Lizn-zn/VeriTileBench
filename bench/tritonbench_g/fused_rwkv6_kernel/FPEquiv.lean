import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.fused_rwkv6_kernel.Proofs.Pair

/-! Public rounded-real FP equivalence for the fused RWKV6 recurrence and its
early-u candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open FusedRwkv6Kernel
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid with the runtime scale, when the source
launches at all. -/
def launch (kernel : ComputeKernel) (c : Shape) (scale : Ext) : List KernelLaunch :=
  if Launches c then [.ofInvocations kernel ((programs c).map (Interface.invocation Exact.back c scale))]
  else []

namespace IO.FP
/-- The q, k, v, w, u and optional initial-state tensors, and the output and
optional final state. -/
def io (c : Shape) (scale : Ext) : ProgramIO Ext Ext :=
  windows (Interface.programIO Exact.back c scale)

/-- The existing positive sizes. -/
def admissible (c : Shape) (scale : Ext) (_xs : (io c scale).Inputs) : Prop :=
  Sizes c
end IO.FP

section
variable (c : Shape) (scale : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c scale) (IO.FP.admissible c scale) where
  launches := fun _ => launch (kernel c) c scale
  outputPrecision := ((IO.FP.io c scale).outputs.map (·.dtype))

/-- The candidate forms the u term early. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c scale) (IO.FP.admissible c scale) where
  launches := fun _ => launch (earlyUKernel c) c scale
  outputPrecision := ((IO.FP.io c scale).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c scale ≡[R] candidate c scale

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c scale R

end

end
end VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP
