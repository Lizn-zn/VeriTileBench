import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.rms_rbe_matmul.Proofs.ProgramPair

/-! Public rounded-real FP equivalence for the RMSNorm + rotary matmul kernel and its
output-address candidate over the complete rectangular grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.RmsRbeMatmul
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Placeholder primitives: invocation backends are not used by launches. -/
def ops : KernelSource.Operations Ext where
  scalar := Exact.back
  power := fun _ x _ => x
  decode := fun _ _ => default
  dot := fun _ _ _ _ _ _ _ _ => default

/-- Every program of the complete rectangular grid. -/
def jobs (fp8 : Bool) (B : Nat) (p : KernelSource.Parameters) : List (Invocation Ext) :=
  (KernelGrid.programs B p).map (PublicIO.invocation ops fp8 p)

namespace IO.FP
/-- The X rows, the W and RMS weights (signed E5 bytes or FP16), and the output in
its selected FP8/FP16 storage. -/
def io (fp8 : Bool) (B : Nat) (p : KernelSource.Parameters) : ProgramIO Ext Ext :=
  windows (PublicIO.io ops fp8 B p)

/-- The existing input domain: signed-byte storage when `fp8` is set. -/
def admissible (fp8 : Bool) (B : Nat) (p : KernelSource.Parameters) (xs : (io fp8 B p).Inputs) : Prop :=
  PublicIO.domain fp8 B p xs
end IO.FP

section
variable (fp8 : Bool) (B : Nat) (p : KernelSource.Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io fp8 B p) (IO.FP.admissible fp8 B p) where
  launches := fun _ => [.ofInvocations (TypedSource.rms_matmul_rbeKernel fp8 (KernelSource.arguments p))
      (jobs fp8 B p)]
  outputPrecision := ((IO.FP.io fp8 B p).outputs.map (·.dtype))

/-- The candidate commutes the output address computation. -/
def candidate : RoundedKernelPair.Program (IO.FP.io fp8 B p) (IO.FP.admissible fp8 B p) where
  launches := fun _ => [.ofInvocations (SourcePair.candidate fp8 p) (jobs fp8 B p)]
  outputPrecision := ((IO.FP.io fp8 B p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original fp8 B p ≡[R] candidate fp8 B p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem fp8 B p R

end

end
end VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
