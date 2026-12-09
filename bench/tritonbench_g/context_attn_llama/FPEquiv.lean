import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.context_attn_llama.Proofs.PairEquivalence
import bench.tritonbench_g.context_attn_llama.IO

/-! Public rounded-real FP equivalence for the complete paged context-attention grid and
its block-end-factored candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ContextAttnLlama.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.ContextAttnLlama
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Query, key and value are stored in FP32. -/
def floatDType : Fin 8 → FloatDType := fun _ => .fp32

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

/-- The existing conditions: three metadata regions separate from the output, and start,
sequence-length and prompt-length metadata that match the host call. -/
def admissible (c : Host.Call) (capacity : RegionBounds) (xs : (io c capacity).Inputs) : Prop :=
  let a := RealInterface.logicalInputs c capacity
    (Algorithm.ctx (RealInterface.programIO c capacity).toAlgorithmMemoryIO 1 floatDType xs 0)
  (c.regions.start ≠ c.regions.out ∧ c.regions.sequence ≠ c.regions.out ∧
    c.regions.prompt ≠ c.regions.out) ∧
  (∀ b, b < c.batches → a.start b = (c.start b : Int)) ∧
  (∀ b, b < c.batches → a.sequence b = ((c.length b + c.prompt b : Nat) : Int)) ∧
  (∀ b, b < c.batches → a.prompt b = (c.prompt b : Int))
end IO.FP

section
variable (c : Host.Call) (capacity : RegionBounds)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c capacity) (IO.FP.admissible c capacity) where
  launches := fun _ => [launch (kernel c.layout c.regions .fp32 (Host.scale c.layout.D)) c]
  outputPrecision := ((IO.FP.io c capacity).outputs.map (·.dtype))

/-- The candidate factors the key-block end bound. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c capacity) (IO.FP.admissible c capacity) where
  launches := fun _ => [launch (blockEndFactoredFP32 c.layout c.regions (Host.scale c.layout.D)) c]
  outputPrecision := ((IO.FP.io c capacity).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c capacity ≡[R] candidate c capacity

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c capacity R

end

end
end VeriTile.Bench.Repairs.ContextAttnLlama.KernelOnly.RoundedFP
