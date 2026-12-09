import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.quantize_kv_copy.Proofs.Pair

/-! Public rounded-real FP equivalence for the grouped KV quantize-and-copy kernel and
its address-early candidate over the complete token/head grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.QuantizeKvCopy.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Kernel
open KernelModels
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Placeholder primitives: invocation backends are not used by launches. -/
def ops : Ops Ext where
  zero := default
  one := default
  levels := default
  abs := id
  divide := fun _ _ => default
  equal := fun _ _ => Bool.false
  maximum := fun _ => default
  convert := fun _ => 0

/-- Every program of the token/head grid. -/
def jobs (p : Parameters) (n : Nat) : List (Invocation Ext) :=
  (List.range n).map (PublicIO.invocation ops p)

namespace IO.FP
/-- The key groups and destination metadata, and the int8 codes and scales at
each decoded slot. -/
def io (p : Parameters) (n : Nat) (dest : Nat → Nat) : ProgramIO Ext Ext :=
  windows (PublicIO.sourceIO ops p n dest)

/-- The existing conditions: groups fit in a block, distinct targets, and metadata
that records the destinations. -/
def admissible (p : Parameters) (n : Nat) (dest : Nat → Nat) (xs : (io p n dest).Inputs) : Prop :=
  p.groups ≤ p.block ∧
    (∀ a b, a < n → b < n →
      KernelGridResult.target p dest a = KernelGridResult.target p dest b → a = b) ∧
    PublicIO.Metadata dest xs
end IO.FP

section
variable (p : Parameters) (n : Nat) (dest : Nat → Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p n dest) (IO.FP.admissible p n dest) where
  launches := fun _ => [.ofInvocations (kernel p) (jobs p n)]
  outputPrecision := ((IO.FP.io p n dest).outputs.map (·.dtype))

/-- The candidate forms the output addresses before the quantization pipeline. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p n dest) (IO.FP.admissible p n dest) where
  launches := fun _ => [.ofInvocations
      (KernelSyntax._fwd_kernel_destindex_copy_quantize_kv_candidateKernel p.groups p.block p.heads)
      (jobs p n)]
  outputPrecision := ((IO.FP.io p n dest).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p n dest ≡[R] candidate p n dest

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p n dest R

end

end
end VeriTile.Bench.Repairs.QuantizeKvCopy.RoundedFP
