import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.rope_embedding.Proofs.SourceBinding
import bench.tritonbench_g.fast_rope_embedding.Proofs.LogicalIO

/-! Public rounded-real FP equivalence for one program of the rotary-embedding kernel and
its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RopeEmbedding.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.FastRopeEmbedding
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Program `(row, group)` of the given source kernel. -/
def launch (kernel : ComputeKernel) (row group : Nat) : KernelLaunch :=
  ⟨kernel, [{ pids := fun ax => if ax = 0 then row else if ax = 1 then group else 0 }]⟩

namespace IO.FP
/-- The query row, cosine and sine windows of the program and the rotated row
(as in the fast rotary-embedding IO that RealCorrect reuses). -/
def io (r : Request) (_QR _CR _SR row group : Nat) : ProgramIO Ext Ext :=
  ofMemory (Interface.memory Ext r row group)

/-- The existing launch condition and the contiguous strides. -/
def admissible (r : Request) (QR CR SR row group : Nat) (_xs : (io r QR CR SR row group).Inputs) : Prop :=
  r.Launched row group ∧ row * QR = row * (r.heads * r.dimension) ∧ CR = r.half ∧ SR = r.half
end IO.FP

section
variable (r : Request) (QR CR SR row group : Nat) (back : Bool)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io r QR CR SR row group) (IO.FP.admissible r QR CR SR row group) where
  launches := fun _ => [launch (Kernels._rope_embeddingKernel "Q" "C" "S" QR CR SR
      r.sequence r.dimension r.heads r.block back) row group]
  outputPrecision := ((IO.FP.io r QR CR SR row group).outputs.map (·.dtype))

/-- The candidate commutes an integer index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io r QR CR SR row group) (IO.FP.admissible r QR CR SR row group) where
  launches := fun _ => [launch (Kernels._rope_embedding_index_commutedKernel "Q" "C" "S" QR CR SR
      r.sequence r.dimension r.heads r.block back) row group]
  outputPrecision := ((IO.FP.io r QR CR SR row group).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original r QR CR SR row group back ≡[R] candidate r QR CR SR row group back

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem r QR CR SR row group back R

end

end
end VeriTile.Bench.Repairs.RopeEmbedding.RoundedFP
