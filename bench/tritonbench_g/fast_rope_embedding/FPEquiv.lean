import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.fast_rope_embedding.Proofs.Support.PairIO

/-! Public rounded-real FP equivalence for one program of the fast rotary-embedding
kernel and its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FastRopeEmbedding.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.RopeEmbedding
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The single program at row `row` and head group `group`. -/
def launch (kernel : ComputeKernel) (row group : Nat) : KernelLaunch :=
  ⟨kernel, [{ pids := fun ax => if ax = 0 then row else if ax = 1 then group else 0 }]⟩

namespace IO.FP
/-- The query row, cosine and sine windows of the program and the rotated row. -/
def io (r : Request) (_QR _CR _SR row group : Nat) : ProgramIO Ext Ext :=
  ofMemory (Interface.memory Ext r row group)

/-- The existing launch condition and the contiguous strides. -/
def admissible (r : Request) (_QR _CR _SR row group : Nat) (_xs : (io r _QR _CR _SR row group).Inputs) : Prop :=
  r.Launched row group ∧ row * _QR = row * (r.heads * r.dimension) ∧
    _CR = r.half ∧ _SR = r.half
end IO.FP

section
variable (r : Request) (QR CR SR : Nat) (backward : Bool) (row group : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io r QR CR SR row group) (IO.FP.admissible r QR CR SR row group) where
  launches := fun _ => [launch (KernelInterface.rawSource r QR CR SR backward Bool.true) row group]
  outputPrecision := ((IO.FP.io r QR CR SR row group).outputs.map (·.dtype))

/-- The candidate commutes the natural-number head-group product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io r QR CR SR row group) (IO.FP.admissible r QR CR SR row group) where
  launches := fun _ => [launch (Kernels.ropeIndexCommuted "Q" "C" "S" QR CR SR
    r.sequence r.dimension r.heads r.block backward) row group]
  outputPrecision := ((IO.FP.io r QR CR SR row group).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original r QR CR SR backward row group ≡[R] candidate r QR CR SR backward row group

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem r QR CR SR backward row group R

end

end
end VeriTile.Bench.Repairs.FastRopeEmbedding.RoundedFP
