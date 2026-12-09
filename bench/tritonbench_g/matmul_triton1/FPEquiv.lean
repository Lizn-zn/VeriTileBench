import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.matmul_triton1.Proofs.Pair

/-! Public rounded-real FP equivalence for the FP32 matrix product and its
hoisted-mask candidate over the complete row-major grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Revision001
open VeriTile.Bench.Repairs.IntScaledMatmul.Revision001
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The input and weight matrices and the output matrix. -/
def io (p : Core.Parameters) : ProgramIO Ext Ext :=
  ofMemory (MatmulIO.memoryIO Ext p)

/-- The existing source, index, storage and grid conditions and separate output. -/
def admissible (p : Core.Parameters) (_xs : (io p).Inputs) : Prop :=
  FiniteSource.Canonical p ∧ FiniteIndex.Ready p ∧ FiniteIndex.StorageBounds p ∧
    Geometry.Valid (Core.geometry p) ∧ p.input ≠ p.output ∧ p.weight ≠ p.output
end IO.FP

section
variable (p : Core.Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.grid (Kernel.source p) (Geometry.count (Core.geometry p))]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate hoists the loop-invariant masks. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.grid (Kernel.maskHoisted p) (Geometry.count (Core.geometry p))]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.MatmulTriton1.RoundedFP
