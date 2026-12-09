import bench.bug_detection.RoundedStrictBridge
import bench.tritonbench_g.matrix_transpose.IO
import bench.tritonbench_g.matrix_transpose.Contract
import bench.tritonbench_g.matrix_transpose.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Repairs.MatrixTranspose.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Repairs.MatrixTranspose
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (m d : Nat) : ProgramIO α α where
  inputs := [⟨.fp16, [m*d], "matrix"⟩]
  outputs := [⟨.fp16, [d*m], "out"⟩]
  scratch := []
  buffers := ["matrix", "out"]
  read := fun _ _ j => TileShape.linearIndex _ j
  inputMask := fun _ _ j => True
  write := fun _ _ j => TileShape.linearIndex _ j
  outputMask := fun _ _ j => True
  scratchWrite := fun _ _ j => TileShape.linearIndex _ j
  scratchMask := fun _ _ j => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- Valid shape/metadata contract, not a numerical rewrite guard.
The bound on floating inputs is supplied separately by StandardInputs. -/
def admissible {α : Type} (m d : Nat) (_vals : (io α m d).Inputs) : Prop :=
  InputContract m d
end IO.FP

section
variable (m d : Nat)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext m d) (IO.FP.admissible m d) where
  launches := fun _ => [.single (kernelKernel "matrix" "out" m d)]
  outputPrecision := [.fp16]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext m d) (IO.FP.admissible m d) where
  launches := fun _ => [.single (kernel_index_commutedKernel "matrix" "out" m d)]
  outputPrecision := [.fp16]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original m d ≡[R] candidate m d

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem m d R
end

end
end VeriTile.Bench.Repairs.MatrixTranspose.RoundedFP
