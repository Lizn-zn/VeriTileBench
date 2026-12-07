import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.block_sparse_attn.Proofs.PairIO

/-! Public rounded-real FP equivalence for the block-sparse attention kernel and its
head-index quotient/remainder candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.BlockSparseAttn.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete three-axis grid, with fresh registers and the
runtime softmax scale. -/
def launch (kernel : ComputeKernel) (p : Parameters) (batches : Nat) : KernelLaunch :=
  ⟨kernel, (PhysicalKernel.programs p batches).map fun id =>
    { arguments := [⟨"softmax_scale", .real, [], fun _ => .fin p.scale⟩]
      clearRegisters := Bool.true
      pids := id.pids
      numPids := some fun _ => 0 }⟩

namespace IO.FP
/-- The CSR row and column tables, the Q, K and V blocks they select, and the
output blocks. -/
def io (p : Parameters) (batches visits : Nat) : ProgramIO Ext Ext :=
  windows (PublicIO.io mathArithmetic Bool.false (fun _ => ⊥) (fun _ => default) p batches visits)

/-- The existing launch geometry and CSR metadata conditions. -/
def admissible (p : Parameters) (batches visits : Nat) (xs : (io p batches visits).Inputs) : Prop :=
  PublicIO.Geometry p ∧ PublicIO.Admissible p batches visits xs
end IO.FP

section
variable (p : Parameters) (batches visits : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p batches visits) (IO.FP.admissible p batches visits) where
  launches := fun _ => [launch (source p) p batches]
  outputPrecision := ((IO.FP.io p batches visits).outputs.map (·.dtype))

/-- The candidate computes the head index by quotient and remainder. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p batches visits) (IO.FP.admissible p batches visits) where
  launches := fun _ => [launch (quotientRemainder p) p batches]
  outputPrecision := ((IO.FP.io p batches visits).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p batches visits ≡[R] candidate p batches visits

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p batches visits R

end

end
end VeriTile.Bench.Repairs.BlockSparseAttn.KernelOnly.RoundedFP
