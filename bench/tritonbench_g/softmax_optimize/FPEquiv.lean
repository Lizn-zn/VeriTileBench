import bench.bug_detection.RoundedStrictBridge
import bench.tritonbench_g.softmax_optimize.IO
import bench.tritonbench_g.softmax_optimize.Kernels

/-! Public rounded-real FP equivalence.  The earlier specification is preserved
in Proofs/LegacyFPEquiv.lean; it does not register the current statement. -/

set_option linter.unusedVariables false

namespace VeriTile.Bench.Repairs.SoftmaxOptimize.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.Repairs.SoftmaxOptimize
open scoped VeriTile.Spec
noncomputable section

namespace IO.FP
/-- Public typed windows for the single launch at pid=0.  The source's
precision tags remain intact; fp32/fp64 use the Structural real carrier.
All active output cells and private scratch windows are declared. -/
def io (α : Type) (Y X : RegionName) (M N : Nat) : ProgramIO α α where
  inputs := [⟨.real, [N], X⟩]
  outputs := [⟨.real, [N], Y⟩]
  scratch := []
  buffers := [X, Y]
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
def admissible {α : Type} (Y X : RegionName) (M N : Nat) (_vals : (io α Y X M N).Inputs) : Prop :=
  0 < M ∧ 0 < N
end IO.FP

section
variable (Y X : RegionName) (M N : Nat)

def original : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext Y X M N) (IO.FP.admissible Y X M N) where
  launches := fun _ => [.single (softmax_kernel_online_v2_repairedKernel Y X M N (Config.tile N))]
  outputPrecision := [.real]

def candidate : RoundedKernelPair.Program (IO.FP.io RoundedExt.Ext Y X M N) (IO.FP.admissible Y X M N) where
  launches := fun _ => [.single (softmax_kernel_online_v2_index_commutedKernel Y X M N (Config.tile N))]
  outputPrecision := [.real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop := original Y X M N ≡[R] candidate Y X M N

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem Y X M N R
end

end
end VeriTile.Bench.Repairs.SoftmaxOptimize.RoundedFP
