import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.int8_quantization.Proofs.BiasFoldIO

/-! Public rounded-real FP equivalence for the per-block int8 quantization kernel and
its bias-folded candidate over every host launch chunk.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Revision002
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Placeholder comparison and conversion primitives; only the memory layout and
program ids are used. -/
private def anyOps : Model.Primitives Ext :=
  ⟨fun _ _ => Bool.false, fun _ _ => Bool.false, fun _ => 0, fun _ _ => default⟩

/-- Each program of each host launch chunk, with the kernel specialized to its
chunk, in launch order. -/
def chunks (kernel : Parameters → Schedule.Program → ComputeKernel) (p : Parameters) :
    List KernelLaunch :=
  (Schedule.programs 0 (QuantizationIO.count p)).map fun w =>
    ⟨kernel p w, [programOf (QuantizationIO.invocation Exact.back anyOps p w)]⟩

namespace IO.FP
/-- The FP32 input rows, and the INT8 output rows and FP32 block scales. -/
def io (p : Parameters) : ProgramIO Ext Ext :=
  windows (QuantizationIO.quantizationIO Exact.back anyOps p)

/-- The existing positive width and block rows. -/
def admissible (p : Parameters) (_xs : (io p).Inputs) : Prop :=
  0 < p.width ∧ 0 < p.blockRows
end IO.FP

section
variable (p : Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => chunks (fun p w => _per_block_int8_repairedKernel (Grid.parameters p w)) p
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate folds the bias into a selected sign. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => chunks (fun p w => _per_block_int8_repaired_candidateKernel (Grid.parameters p w)) p
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
