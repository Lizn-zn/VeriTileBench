import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.cache_transform_triton.Proofs.PairIO

/-! Public rounded-real FP equivalence for the cache row-gather copy and its
shared quotient/remainder address candidate over every program of the launch.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.CacheTransform.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.CacheTransform
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- Signed row metadata, the byte cache and the gathered output bytes. -/
def io (p : Parameters) (n capacity : Nat) : ProgramIO Ext Ext :=
  windows (cacheIO Exact.back p n capacity)

/-- The existing launch constants and the metadata/payload domain. -/
def admissible (p : Parameters) (n capacity : Nat) (xs : (io p n capacity).Inputs) : Prop :=
  p.start = 0 ∧ p.block = 256 ∧ blocks p.count ≤ gridLimit ∧
    CacheIO.Domain Exact.back p n capacity xs
end IO.FP

section
variable (p : Parameters) (n capacity : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p n capacity) (IO.FP.admissible p n capacity) where
  launches := fun _ => [.ofJobs (source p) (jobs Exact.back p (blocks p.count))]
  outputPrecision := ((IO.FP.io p n capacity).outputs.map (·.dtype))

/-- The candidate computes the row quotient once and reuses it for the remainder. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p n capacity) (IO.FP.admissible p n capacity) where
  launches := fun _ => [.ofJobs (quotientRemainder p) (jobs Exact.back p (blocks p.count))]
  outputPrecision := ((IO.FP.io p n capacity).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p n capacity ≡[R] candidate p n capacity

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p n capacity R

end

end
end VeriTile.Bench.Repairs.CacheTransform.RoundedFP
