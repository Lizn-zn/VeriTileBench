import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.matmul_leakyrelu_fp8.Proofs.PairIO

/-! Public rounded-real FP equivalence for the matrix product with leaky-ReLU
epilogue and its right-slope candidate over the complete grouped grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MatmulLeakyreluFp8ScalarCast.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open MatmulLeakyreluFp8
open MatmulLeakyreluFp8.Checked
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every tile program of the grouped grid. -/
def launch (kernel : ComputeKernel) (g : KernelBuffers.Geometry) : KernelLaunch :=
  ⟨kernel, (Source.tiles g.problem).map fun pid =>
    { pids := fun _ => pid, setPids := fun ax => decide (ax = 0) }⟩

namespace IO.FP
/-- The strided `A` and `B` matrices and the FP16 output `C`. -/
def io (g : KernelBuffers.Geometry) (b : KernelBuffers.Buffers) : ProgramIO Ext Ext :=
  { inputs := IO.inputs g
    outputs := IO.outputs g
    scratch := []
    buffers := ["A", "B", "C"]
    read := fun i _ => match i with
      | ⟨0, _⟩ => fun j => j.1.val * b.A.rowStride + j.2.1.val * b.A.columnStride
      | ⟨1, _⟩ => fun j => j.1.val * b.B.rowStride + j.2.1.val * b.B.columnStride
      | ⟨_ + 2, h⟩ => False.elim (by simp at h)
    inputMask := fun _ _ _ => True
    write := fun o _ => match o with
      | ⟨0, _⟩ => fun j => j.1.val * b.C.rowStride + j.2.1.val * b.C.columnStride
      | ⟨_ + 1, h⟩ => False.elim (by simp at h)
    outputMask := fun _ _ _ => True
    scratchWrite := fun k => k.elim0
    scratchMask := fun k => k.elim0
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- The existing buffer layout condition. -/
def admissible (g : KernelBuffers.Geometry) (b : KernelBuffers.Buffers) (_xs : (io g b).Inputs) : Prop :=
  KernelBuffers.Layout g b
end IO.FP

section
variable (g : KernelBuffers.Geometry) (b : KernelBuffers.Buffers)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io g b) (IO.FP.admissible g b) where
  launches := fun _ => [launch (Execution.source g.problem (b.views g)) g]
  outputPrecision := ((IO.FP.io g b).outputs.map (·.dtype))

/-- The candidate multiplies by the slope on the right. -/
def candidate : RoundedKernelPair.Program (IO.FP.io g b) (IO.FP.admissible g b) where
  launches := fun _ => [launch (Pair.candidate g.problem (b.views g)) g]
  outputPrecision := ((IO.FP.io g b).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original g b ≡[R] candidate g b

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem g b R

end

end
end VeriTile.Bench.Repairs.MatmulLeakyreluFp8ScalarCast.RoundedFP
