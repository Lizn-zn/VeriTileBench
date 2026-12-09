import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.context_attn_fwd.Proofs.PairEquivalence
import bench.tritonbench_g.context_attn_fwd.IO

/-! Public rounded-real FP equivalence for the complete context-attention grid and its
block-end-factored candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ContextAttnFwd.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.ContextAttnFwd
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Query, key and value are stored in FP32. -/
def floatDType : Fin 6 → FloatDType := fun _ => .fp32

/-- Every program of the grid `g`, with its program ids. -/
def launch (k : ComputeKernel) (g : Grid) : KernelLaunch :=
  ⟨k, (Finset.univ.toList : List (GridIndex g)).map fun idx =>
    { pids := idx.toPids, numPids := some g.toNumPids }⟩

namespace IO.FP
/-- The whole query, key, value and metadata regions (up to `extent`) and the output lanes
of the existing Algorithm IO, whose addresses depend on the metadata values; query,
key and value are FP32 and the metadata are signed integers. -/
def io (p : Layout) (r : Regions) (extent : RegionBounds) (g : Grid) (scale : ℝ) : ProgramIO Ext Ext :=
  ofAlgorithmAt (RealInterface.io p r extent g scale).toAlgorithmMemoryIO (fun _ => 0)
    floatDType (fun _ => .fp32)

/-- The existing launch condition: a positive key block. -/
def admissible (p : Layout) (r : Regions) (extent : RegionBounds) (g : Grid) (scale : ℝ) (_xs : (io p r extent g scale).Inputs) : Prop :=
  0 < p.BN
end IO.FP

section
variable (p : Layout) (r : Regions) (extent : RegionBounds) (g : Grid) (scale : ℝ)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p r extent g scale) (IO.FP.admissible p r extent g scale) where
  launches := fun _ => [launch (kernel p r .fp32 scale) g]
  outputPrecision := ((IO.FP.io p r extent g scale).outputs.map (·.dtype))

/-- The candidate factors the key-block end bound. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p r extent g scale) (IO.FP.admissible p r extent g scale) where
  launches := fun _ => [launch (blockEndFactoredFP32 p r scale) g]
  outputPrecision := ((IO.FP.io p r extent g scale).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p r extent g scale ≡[R] candidate p r extent g scale

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p r extent g scale R

end

end
end VeriTile.Bench.Repairs.ContextAttnFwd.RoundedFP
