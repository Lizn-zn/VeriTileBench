import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.chunk_gate_recurrence.Proofs.PairResult

/-! Public rounded-real FP equivalence for one program of the gated recurrence
forward or backward kernel and its sum-left candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ChunkGateRecurrence.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelProgram
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The state and decay tensors and optional seed, and the outputs of the selected
forward or backward kernel, for program `p`. -/
def io (kind : KernelProgram.Kind) (c : Shape) (s : SeedStrides) (seed : Bool) (p : Program c) : ProgramIO Ext Ext :=
  windows (IO.program Exact.back kind c s seed p)

/-- The existing nonempty time axis. -/
def admissible (kind : KernelProgram.Kind) (c : Shape) (s : SeedStrides) (seed : Bool) (p : Program c) (_xs : (io kind c s seed p).Inputs) : Prop :=
  0 < c.N
end IO.FP

section
variable (kind : KernelProgram.Kind) (c : Shape) (s : SeedStrides) (seed : Bool) (p : Program c)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io kind c s seed p) (IO.FP.admissible kind c s seed p) where
  launches := fun _ => [.ofJobs (source kind c s seed) [IO.launch Exact.back kind c s seed p]]
  outputPrecision := ((IO.FP.io kind c s seed p).outputs.map (·.dtype))

/-- The candidate adds the product on the left. -/
def candidate : RoundedKernelPair.Program (IO.FP.io kind c s seed p) (IO.FP.admissible kind c s seed p) where
  launches := fun _ => [.ofJobs (ProgramPair.candidateSource kind c s seed) [IO.launch Exact.back kind c s seed p]]
  outputPrecision := ((IO.FP.io kind c s seed p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original kind c s seed p ≡[R] candidate kind c s seed p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem kind c s seed p R

end

end
end VeriTile.Bench.Repairs.ChunkGateRecurrence.RoundedFP
