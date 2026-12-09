import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Array
import bench.tritonbench_g.mixed_sparse_attention.Proofs.FusedGrid

/-! Public rounded-real FP equivalence for the complete mixed sparse-attention grid and its
fused zero-mask candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Whole002 Source Whole Checked
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- One launch of every program of the grid; programs run in any order (the earlier
statement admits every permutation as the work order). -/
def launches (k : ComputeKernel) (c : Config) : List KernelLaunch :=
  [⟨k, (programs (grid c)).map fun p =>
    { pids := ids p, numPids := some (dimensions (grid c)), clearRegisters := Bool.true }⟩]

/-- The eight source arrays as arrays, from their channels up to the capacities. -/
abbrev arrays (c : Config) (caps : Fin (KernelIO.inputs c).length → Nat)
    (xs : ChannelValues Ext (List.ofFn (ArrayIO.whole (KernelIO.inputs c) caps))) :
    KernelIO.Values Ext c :=
  ArrayIO.extend (KernelIO.inputs c) caps xs

namespace IO.FP
/-- Q, K, V and the five natural-number metadata arrays, each up to a capacity (the sparse
reads are gathers through the metadata), and the output rows of every sequence. -/
def io (c : Config) (caps : Fin (KernelIO.inputs c).length → Nat) : ProgramIO Ext Ext :=
  ofArrayUpTo (KernelIO.inputs c) caps (KernelIO.outputs c)
    [c.q,c.k,c.v,Region.cast c.seq,Region.cast c.blocks,Region.cast c.offsets,
      Region.cast c.counts,Region.cast c.columns,c.out]
    (fun | ⟨0,_⟩,_,i => KernelIO.address c i)
    (fun | ⟨0,_⟩,ys,i => KernelIO.active c ys i)

/-- Every offset the earlier IO reads (computed from the metadata) lies within its
array's capacity, the earlier sequence-length domain, and the earlier separation,
contiguity and block-size conditions. -/
def admissible (c : Config) (caps : Fin (KernelIO.inputs c).length → Nat) (xs : (io c caps).Inputs) : Prop :=
  (∀ i, ∀ off ∈ KernelIO.reads c i (arrays c caps xs), off < caps i) ∧
    KernelIO.domain c (arrays c caps xs) ∧
    Separated c ∧ Contiguous c ∧ 0 < c.BM ∧ 0 < c.BN
end IO.FP

section
variable (c : Config) (caps : Fin (KernelIO.inputs c).length → Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c caps) (IO.FP.admissible c caps) where
  launches := fun _ => launches (kernel c) c
  outputPrecision := ((IO.FP.io c caps).outputs.map (·.dtype))

/-- The candidate fuses an FP32 zero-tile assignment with the masked selection that
follows it. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c caps) (IO.FP.admissible c caps) where
  launches := fun _ => launches (FusedMask.kernel c) c
  outputPrecision := ((IO.FP.io c caps).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c caps ≡[R] candidate c caps

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c caps R

end

end
end VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
