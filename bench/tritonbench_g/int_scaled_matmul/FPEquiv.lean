import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.int_scaled_matmul.Proofs.Support.CandidateIO

/-! Public rounded-real FP equivalence for the unscaled and row-scaled integer
matrix products and their candidates over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Revision001
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The unscaled kernel's strided input, weight and output matrices. -/
def unscaledIO (p : BlockWord.Parameters) : ProgramIO Ext Ext where
  inputs := IntIO.inputs p
  outputs := IntIO.outputs p
  buffers := [p.input, p.weight, p.output]
  scratch := []
  read := Fin.cases (fun _ j => j.1.val * p.inputRowStride + j.2.1.val * p.inputInnerStride)
    (Fin.cases (fun _ j => j.1.val * p.weightInnerStride + j.2.1.val * p.weightColumnStride)
      (fun i => i.elim0))
  inputMask := fun _ _ _ => 0 < p.rows ∧ 0 < p.columns
  write := Fin.cases (fun _ j => j.1.val * p.outputRowStride + j.2.1.val * p.outputColumnStride)
    (fun i => i.elim0)
  outputMask := fun _ _ _ => True
  scratchWrite := fun k => k.elim0
  scratchMask := fun k => k.elim0
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The selected kernel and its launch parameters. -/
inductive Selected
  | unscaled (p : BlockWord.Parameters)
  | scaled (p : ScaledWord.Parameters)

namespace IO.FP
/-- The integer input and weight matrices, the row scales of the scaled kernel and
the output matrix. -/
def io (k : Selected) : ProgramIO Ext Ext :=
  match k with
  | .unscaled p => unscaledIO p
  | .scaled p => ofMemory (ScaledIO.memory (α := Ext) p)

/-- The existing grid, block, cover and output-separation conditions. -/
def admissible (k : Selected) (_xs : (io k).Inputs) : Prop :=
  match k with
  | .unscaled p => Geometry.Valid (BlockWord.geometry p) ∧ 0 < p.blockInner ∧
      p.input ≠ p.output ∧ p.weight ≠ p.output
  | .scaled p => Geometry.Valid (ScaledWord.geometry p) ∧
      (p.even = Bool.true → p.inner = p.steps * p.blockInner) ∧
      p.inner ≤ p.steps * p.blockInner ∧
      p.input ≠ p.output ∧ p.weight ≠ p.output ∧ p.scale ≠ p.output
end IO.FP

section
variable (p₁ : BlockWord.Parameters) (p₂ : ScaledWord.Parameters)

/-- The unscaled integer product over its complete grid. -/
def originalUnscaled : RoundedKernelPair.Program (IO.FP.io (.unscaled p₁)) (IO.FP.admissible (.unscaled p₁)) where
  launches := fun _ => [.grid (Kernels.unscaled p₁) (Geometry.count (BlockWord.geometry p₁))]
  outputPrecision := ((IO.FP.io (.unscaled p₁)).outputs.map (·.dtype))

/-- The unscaled candidate removes the accumulator copy. -/
def candidateUnscaled : RoundedKernelPair.Program (IO.FP.io (.unscaled p₁)) (IO.FP.admissible (.unscaled p₁)) where
  launches := fun _ => [.grid (Kernels.unscaledCopyFree p₁) (Geometry.count (BlockWord.geometry p₁))]
  outputPrecision := ((IO.FP.io (.unscaled p₁)).outputs.map (·.dtype))

/-- The row-scaled integer product over its complete grid. -/
def originalScaled : RoundedKernelPair.Program (IO.FP.io (.scaled p₂)) (IO.FP.admissible (.scaled p₂)) where
  launches := fun _ => [.grid (Kernels.scaled p₂) (Geometry.count (ScaledWord.geometry p₂))]
  outputPrecision := ((IO.FP.io (.scaled p₂)).outputs.map (·.dtype))

/-- The scaled candidate shares the block indices. -/
def candidateScaled : RoundedKernelPair.Program (IO.FP.io (.scaled p₂)) (IO.FP.admissible (.scaled p₂)) where
  launches := fun _ => [.grid (Kernels.scaledSharedIndices p₂) (Geometry.count (ScaledWord.geometry p₂))]
  outputPrecision := ((IO.FP.io (.scaled p₂)).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemUnscaled (R : Rules) : Prop :=
  originalUnscaled p₁ ≡[R] candidateUnscaled p₁

abbrev inequivalenceProblemUnscaled (R : Rules) : Prop := ¬ equivalenceProblemUnscaled p₁ R

def equivalenceProblemScaled (R : Rules) : Prop :=
  originalScaled p₂ ≡[R] candidateScaled p₂

abbrev inequivalenceProblemScaled (R : Rules) : Prop := ¬ equivalenceProblemScaled p₂ R

end

end
end VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
