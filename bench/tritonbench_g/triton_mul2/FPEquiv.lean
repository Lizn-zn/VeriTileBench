import bench.bug_detection.RoundedStrictBridge
import bench.tritonbench_g.triton_mul2.IO
import bench.tritonbench_g.triton_mul2.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Repairs.TritonMul2.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Repairs.TritonMul2
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (X O : RegionName) (n B : Nat) : ProgramIO α α where
  inputs := [⟨.real, [B], X⟩]
  outputs := [⟨.real, [B], O⟩]
  scratch := []
  buffers := [X, O]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ j => TileShape.linearIndex _ j < n
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ j => TileShape.linearIndex _ j < n
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ j => TileShape.linearIndex _ j < n
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- Valid shape/metadata contract, not a numerical rewrite guard.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (X O : RegionName) (n B : Nat) (_vals : (io α X O n B).Inputs) : Prop :=
  True
end IO.FP

section
variable (X O : RegionName) (n B : Nat)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext X O n B) (IO.FP.admissible X O n B) where
  launches := fun _ => [.single (mul2_kernel X O n B)]
  outputPrecision := [.real]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext X O n B) (IO.FP.admissible X O n B) where
  launches := fun _ => [.single (mul2_commuted_kernel X O n B)]
  outputPrecision := [.real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original X O n B ≡[R] candidate X O n B

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem X O n B R
end

end
end VeriTile.Bench.Repairs.TritonMul2.RoundedFP

namespace VeriTile.Bench.Repairs.TritonMul2.RoundedFP.Inplace
open VeriTile Triton FP.Structural
open VeriTile.Bench.Repairs.TritonMul2
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (X : RegionName) (n B : Nat) : ProgramIO α α where
  inputs := [⟨.real, [B], X⟩]
  outputs := [⟨.real, [B], X⟩]
  scratch := []
  buffers := [X]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ j => TileShape.linearIndex _ j < n
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ j => TileShape.linearIndex _ j < n
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ j => TileShape.linearIndex _ j < n
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- Valid shape/metadata contract, not a numerical rewrite guard.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (X : RegionName) (n B : Nat) (_vals : (io α X n B).Inputs) : Prop :=
  True
end IO.FP

section
variable (X : RegionName) (n B : Nat)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext X n B) (IO.FP.admissible X n B) where
  launches := fun _ => [.single (mul2_inplace_kernel X n B)]
  outputPrecision := [.real]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext X n B) (IO.FP.admissible X n B) where
  launches := fun _ => [.single (mul2_inplace_commuted_kernel X n B)]
  outputPrecision := [.real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original X n B ≡[R] candidate X n B

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem X n B R
end

end
end VeriTile.Bench.Repairs.TritonMul2.RoundedFP.Inplace
