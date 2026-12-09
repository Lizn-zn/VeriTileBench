import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.quantize_kv_transform.Proofs.Pair

/-! Public rounded-real FP equivalence for the KV quantization kernel and its
address-early candidate over the complete token grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.QuantizeKvTransform.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelSource
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The input rows and destination metadata, and the int8 codes and FP32 scales
scattered to each token's destination. -/
def io (p : Parameters) (count : Nat) : ProgramIO Ext Ext :=
  windows (IO.quantizeIO Exact.back p count [])

/-- The existing conditions: positive width, covered heads and columns, and
nonnegative distinct destinations. -/
def admissible (p : Parameters) (count : Nat) (xs : (io p count).Inputs) : Prop :=
  0 < p.width ∧ p.heads ≤ p.height ∧ p.columns ≤ p.width ∧ IO.Destinations p count xs
end IO.FP

section
variable (p : Parameters) (count : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p count) (IO.FP.admissible p count) where
  launches := fun _ => [.ofInvocations (_fwd_kernel_destindex_copy_quantize_kvKernel p)
      (IO.schedule Exact.back p (List.range count))]
  outputPrecision := ((IO.FP.io p count).outputs.map (·.dtype))

/-- The candidate forms the output pointers before the quantization. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p count) (IO.FP.admissible p count) where
  launches := fun _ => [.ofInvocations (KernelSource._fwd_kernel_destindex_copy_quantize_kv_candidateKernel p)
      (IO.schedule Exact.back p (List.range count))]
  outputPrecision := ((IO.FP.io p count).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p count ≡[R] candidate p count

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p count R

end

end
end VeriTile.Bench.Repairs.QuantizeKvTransform.RoundedFP
