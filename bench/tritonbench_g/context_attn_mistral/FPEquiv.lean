import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.context_attn_mistral.Proofs.PairEquivalence
import bench.tritonbench_g.context_attn_mistral.IO

/-! Public rounded-real FP equivalence for the complete sliding-window context-attention
grid and its block-start-reused candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ContextAttnMistralKernel.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.ContextAttnMistral
open VeriTile.Bench.Repairs.ContextAttnMistral
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Query, key and value are stored in FP32. -/
def floatDType : Fin 5 → FloatDType := fun _ => .fp32

/-- Every program of the complete grid, with the existing program ids. -/
def launch (k : ComputeKernel) (c : Host.Call) : KernelLaunch :=
  ⟨k, (Finset.univ.toList : List (GridIndex c.grid)).map fun idx =>
    { pids := idx.toPids, numPids := some c.grid.toNumPids }⟩

namespace IO.FP
/-- The whole query, key, value and metadata regions (up to `capacity`) and the gathered
output lanes of the existing Algorithm IO; query, key and value are FP32 and the
metadata are signed integers. -/
def io (c : Host.Call) (capacity : RegionBounds) : ProgramIO Ext Ext :=
  ofAlgorithmAt (RealInterface.programIO c capacity).toAlgorithmMemoryIO (fun _ => 0)
    floatDType (fun _ => .fp32)

/-- The existing conditions: the start and length regions are separate from the output,
and their values match the host call. -/
def admissible (c : Host.Call) (capacity : RegionBounds) (xs : (io c capacity).Inputs) : Prop :=
  (c.regions.out ≠ c.regions.start ∧ c.regions.out ≠ c.regions.sequence) ∧
  RealInterface.Metadata c capacity
    (Algorithm.ctx (RealInterface.programIO c capacity).toAlgorithmMemoryIO 1 floatDType xs 0)
end IO.FP

section
variable (c : Host.Call) (capacity : RegionBounds)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c capacity) (IO.FP.admissible c capacity) where
  launches := fun _ => [launch (KernelSource.original c.layout c.regions (Host.scale c.layout.D)) c]
  outputPrecision := ((IO.FP.io c capacity).outputs.map (·.dtype))

/-- The candidate reuses the block start offset. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c capacity) (IO.FP.admissible c capacity) where
  launches := fun _ => [launch (KernelSource.candidate c.layout c.regions (Host.scale c.layout.D)) c]
  outputPrecision := ((IO.FP.io c capacity).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c capacity ≡[R] candidate c capacity

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c capacity R

end

end
end VeriTile.Bench.Repairs.ContextAttnMistralKernel.RoundedFP
