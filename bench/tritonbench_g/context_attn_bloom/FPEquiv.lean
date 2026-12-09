import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.context_attn_bloom.Proofs.ProgramPair
import bench.tritonbench_g.context_attn_bloom.IO

/-! Public rounded-real FP equivalence for the complete metadata-selected context-attention
grid and its row-origin-reuse candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ContextAttnBloomWhole001.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.ContextAttnBloom.Program
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Query, key and value are stored in FP32. -/
def floatDType : Fin 8 → FloatDType := fun _ => .fp32

open Classical in
/-- The existing metadata-dependent decision: when some batch has new tokens,
every program of the complete grid with the existing program ids; else nothing. -/
def launches (k : ComputeKernel) (g : Raw.Geometry) (needed : Prop) : List KernelLaunch :=
  if needed then
    [⟨k, (KernelIO.jobs g).map fun idx =>
      { pids := idx.toPids, numPids := some (Host.grid g.arguments).toNumPids }⟩]
  else []

namespace IO.FP
/-- The whole query, key, value and five metadata regions (up to `extent`) and the output
lanes of the existing Algorithm IO, whose addresses depend on the metadata values;
query, key and value are FP32 and the metadata are signed integers. -/
def io (g : Raw.Geometry) (r : Regions) (extent : RegionBounds) : ProgramIO Ext Ext :=
  ofAlgorithmAt (RealKernelIO.io g r extent).toAlgorithmMemoryIO (fun _ => 0)
    floatDType (fun _ => .fp32)

/-- The existing domain: an empty grid, or the original metadata and layout conditions. -/
def admissible (g : Raw.Geometry) (r : Regions) (extent : RegionBounds) (xs : (io g r extent).Inputs) : Prop :=
  PublicDomain.real g r extent
    (Algorithm.ctx (RealKernelIO.io g r extent).toAlgorithmMemoryIO 1 floatDType xs 0)
end IO.FP

section
variable (g : Raw.Geometry) (r : Regions) (extent : RegionBounds)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io g r extent) (IO.FP.admissible g r extent) where
  launches := fun xs => launches (kernel (Host.layout g.arguments) r (Host.scale g.arguments)) g
    (KernelIO.needed g r extent (RealKernelIO.toValues r extent
      (Algorithm.ctx (RealKernelIO.io g r extent).toAlgorithmMemoryIO 1 floatDType xs 0)))
  outputPrecision := ((IO.FP.io g r extent).outputs.map (·.dtype))

/-- The candidate reuses the row origin. -/
def candidate : RoundedKernelPair.Program (IO.FP.io g r extent) (IO.FP.admissible g r extent) where
  launches := fun xs => launches (IndexCSE.candidate (Host.layout g.arguments) r (Host.scale g.arguments)) g
    (KernelIO.needed g r extent (RealKernelIO.toValues r extent
      (Algorithm.ctx (RealKernelIO.io g r extent).toAlgorithmMemoryIO 1 floatDType xs 0)))
  outputPrecision := ((IO.FP.io g r extent).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original g r extent ≡[R] candidate g r extent

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem g r extent R

end

end
end VeriTile.Bench.Repairs.ContextAttnBloomWhole001.RoundedFP
