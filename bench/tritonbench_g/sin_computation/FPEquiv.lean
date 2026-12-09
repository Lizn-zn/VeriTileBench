import bench.bug_detection.RoundedStrictBridge
import bench.tritonbench_g.sin_computation.IO
import bench.tritonbench_g.sin_computation.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Repairs.SinComputation.Contiguous.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Repairs.SinComputation.Contiguous
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (X O : RegionName) (n : Nat) : ProgramIO α α where
  inputs := [⟨.real, [blockSize], X⟩]
  outputs := [⟨.real, [blockSize], O⟩]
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
def admissible {α : Type} (X O : RegionName) (n : Nat) (_vals : (io α X O n).Inputs) : Prop :=
  True
end IO.FP

section
variable (X O : RegionName) (n : Nat)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext X O n) (IO.FP.admissible X O n) where
  launches := fun _ => [.single (sin_kernel X O n blockSize)]
  outputPrecision := [.real]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext X O n) (IO.FP.admissible X O n) where
  launches := fun _ => [.single (sin_kernel_index_commutedKernel X O n blockSize)]
  outputPrecision := [.real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original X O n ≡[R] candidate X O n

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem X O n R
end

end
end VeriTile.Bench.Repairs.SinComputation.Contiguous.RoundedFP
