import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.chunk_retention.Proofs.ScaleFirstPair

/-! Public rounded-real FP equivalence for one program of a selected chunked-retention
stage and its scale-first candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ChunkRetention.Whole001.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelPacket
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The inputs and every output of the selected stage, for program `p` of `grid`. -/
def io (a : Call) (p grid : Nat → Nat) : ProgramIO Ext Ext :=
  windows (PublicIO.io (α := Ext) Exact.back id id a p grid)

/-- The existing legal program-id and grid condition. -/
def admissible (a : Call) (p grid : Nat → Nat) (_xs : (io a p grid).Inputs) : Prop :=
  PublicIO.Legal a p grid
end IO.FP

section
variable (a : Call) (p grid : Nat → Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io a p grid) (IO.FP.admissible a p grid) where
  launches := fun _ => [.ofJobs a.kernel [PublicIO.launch Exact.back a p grid]]
  outputPrecision := ((IO.FP.io a p grid).outputs.map (·.dtype))

/-- The candidate multiplies by the scale first in the forward output. -/
def candidate : RoundedKernelPair.Program (IO.FP.io a p grid) (IO.FP.admissible a p grid) where
  launches := fun _ => [.ofJobs (PairIO.candidateKernel a) [PublicIO.launch Exact.back a p grid]]
  outputPrecision := ((IO.FP.io a p grid).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original a p grid ≡[R] candidate a p grid

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem a p grid R

end

end
end VeriTile.Bench.Repairs.ChunkRetention.Whole001.RoundedFP
