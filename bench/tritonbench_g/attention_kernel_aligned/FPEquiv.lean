import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.attention_kernel_aligned.IO
import bench.tritonbench_g.attention_kernel_aligned.Proofs.BF16Complete

/-! Public rounded-real FP equivalence for the aligned attention kernel and its
query-early candidate over the complete grid, with fp16 and with bf16 storage.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.AttentionKernelAligned
open Full Whole
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid, with fresh registers. -/
def launch (kernel : ComputeKernel) (p : Parameters) : KernelLaunch :=
  ⟨kernel, (programs (grid p)).map fun pid =>
    { clearRegisters := Bool.true, pids := ids pid, numPids := some (dimensions (grid p)) }⟩

namespace IO.FP
/-- The complete Q, K, V and output tensors with storage type `dtype`. -/
def io (dtype : TileDType) (p : Parameters) : ProgramIO Ext Ext :=
  ofMemory (Interface.layout Ext dtype p)

/-- The existing launch conditions: the source guard, and separated regions
whenever the grid is nonempty. -/
def admissible (dtype : TileDType) (p : Parameters) (_vals : (io dtype p).Inputs) : Prop :=
  Nonempty (Guard p) ∧ (Whole.Nonempty p → Separated p)
end IO.FP

section
variable (p : Parameters)

/-- The original source with fp16 storage. -/
def originalFp16 : RoundedKernelPair.Program (IO.FP.io .fp16 p) (IO.FP.admissible .fp16 p) where
  launches := fun _ => [launch (Source.source p) p]
  outputPrecision := ((IO.FP.io .fp16 p).outputs.map (·.dtype))

/-- The candidate loads the query block before the key loop (fp16 storage). -/
def candidateFp16 : RoundedKernelPair.Program (IO.FP.io .fp16 p) (IO.FP.admissible .fp16 p) where
  launches := fun _ => [launch (Source.queryEarly p) p]
  outputPrecision := ((IO.FP.io .fp16 p).outputs.map (·.dtype))

/-- The original source with bf16 storage. -/
def originalBf16 : RoundedKernelPair.Program (IO.FP.io .bf16 p) (IO.FP.admissible .bf16 p) where
  launches := fun _ => [launch (BF16.Source.source p) p]
  outputPrecision := ((IO.FP.io .bf16 p).outputs.map (·.dtype))

/-- The candidate loads the query block before the key loop (bf16 storage). -/
def candidateBf16 : RoundedKernelPair.Program (IO.FP.io .bf16 p) (IO.FP.admissible .bf16 p) where
  launches := fun _ => [launch (BF16.Source.queryEarly p) p]
  outputPrecision := ((IO.FP.io .bf16 p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemFp16 (R : Rules) : Prop :=
  originalFp16 p ≡[R] candidateFp16 p

abbrev inequivalenceProblemFp16 (R : Rules) : Prop := ¬ equivalenceProblemFp16 p R

def equivalenceProblemBf16 (R : Rules) : Prop :=
  originalBf16 p ≡[R] candidateBf16 p

abbrev inequivalenceProblemBf16 (R : Rules) : Prop := ¬ equivalenceProblemBf16 p R

end

end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
