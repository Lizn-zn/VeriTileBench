import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.destindex_copy_kv2.Proofs.Rewrite
import bench.tritonbench_g.destindex_copy_kv2.IO

/-! Public rounded-real FP equivalence for the destination-index KV copy and its
index-commuted candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.DestindexCopyKv2.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete copy grid. -/
def jobs (c : Config) : List (Invocation Ext) :=
  (List.range c.count).map (CopyIO.invocation Exact.back c)

namespace IO.FP
/-- The FP32 payload rows and signed destinations, and the scattered output rows. -/
def io (c : Config) : ProgramIO Ext Ext :=
  windows (CopyIO.copyIO Exact.back c [])

/-- Destinations are nonnegative and distinct; the head width fits one block. -/
def admissible (c : Config) (xs : (io c).Inputs) : Prop :=
  CopyIO.Admissible c xs ∧ block c.dims = c.dims
end IO.FP

section
variable (c : Config)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [.ofJobs (kernel (layout c)) (jobs c)]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

/-- The candidate commutes the signed integer index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [.ofJobs (indexCommutedKernel (layout c)) (jobs c)]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c ≡[R] candidate c

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c R

end

end
end VeriTile.Bench.Repairs.DestindexCopyKv2.RoundedFP
