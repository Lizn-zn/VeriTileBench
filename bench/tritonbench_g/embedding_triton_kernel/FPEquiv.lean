import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.embedding_triton_kernel.Proofs.Rewrite
import bench.tritonbench_g.embedding_triton_kernel.IO

/-! Public rounded-real FP equivalence for one program of the embedding lookup and
its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.EmbeddingTritonKernel.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The 64 token ids of program `pid` and the weight rows they select, and the
gathered output rows. -/
def io (p : Parameters) (pid : Nat) : ProgramIO Ext Ext :=
  windows (IO.embeddingIO Exact.back default Bool.false p pid)

/-- The existing output layout and signed-id conditions. -/
def admissible (p : Parameters) (pid : Nat) (xs : (io p pid).Inputs) : Prop :=
  Execution.Layout p ∧ IO.signed p pid xs
end IO.FP

section
variable (p : Parameters) (pid : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p pid) (IO.FP.admissible p pid) where
  launches := fun _ => [.at (embedding_kernel_repairedKernel .int32 p) pid]
  outputPrecision := ((IO.FP.io p pid).outputs.map (·.dtype))

/-- The candidate commutes the integer index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p pid) (IO.FP.admissible p pid) where
  launches := fun _ => [.at (embedding_kernel_index_commutedKernel .int32 p) pid]
  outputPrecision := ((IO.FP.io p pid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p pid ≡[R] candidate p pid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p pid R

end

end
end VeriTile.Bench.Repairs.EmbeddingTritonKernel.RoundedFP
