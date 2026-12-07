import bench.bug_detection.RoundedStrictBridge
import bench.tritonbench_g.dropout_triton.IO
import bench.tritonbench_g.dropout_triton.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Repairs.DropoutTriton.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Repairs.DropoutTriton
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (n : Nat) (p : ℝ) : ProgramIO α α where
  inputs := [⟨.real, [blockSize], "x"⟩, ⟨.int, [blockSize], "keep"⟩]
  outputs := [⟨.real, [blockSize], "out"⟩]
  scratch := []
  buffers := ["x", "keep", "out"]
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
def admissible {α : Type} (n : Nat) (p : ℝ) (_vals : (io α n p).Inputs) : Prop :=
  True
end IO.FP

section
variable (n : Nat) (p : ℝ)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext n p) (IO.FP.admissible n p) where
  launches := fun _ => [.single (kernel n p)]
  outputPrecision := [.real]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext n p) (IO.FP.admissible n p) where
  launches := fun _ => [.single (indexCommutedKernel n p)]
  outputPrecision := [.real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original n p ≡[R] candidate n p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem n p R
end

end
end VeriTile.Bench.Repairs.DropoutTriton.RoundedFP
