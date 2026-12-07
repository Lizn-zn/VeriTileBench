import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.kldiv_compute.IO
import bench.tritonbench_g.kldiv_compute.Proofs.Equivalence

/-! Public rounded-real FP equivalence for the elementwise KL-divergence kernel and its
address-commuted candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.KldivCompute.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.VectorAddition
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid. -/
def jobs (p : Parameters) : List (Invocation Ext) :=
  (List.range (ValueProofs.gridCount p)).map (PublicIO.invocation Exact.back p)

namespace IO.FP
/-- The x and y vectors and the elementwise output vector. -/
def io (p : Parameters) : ProgramIO Ext Ext :=
  windows (PublicIO.io Exact.back p)

/-- No condition beyond the call. -/
def admissible (p : Parameters) (_xs : (io p).Inputs) : Prop :=
  True
end IO.FP

section
variable (p : Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofJobs (KernelDSL.kernel p) (jobs p)]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate computes `B * pid` instead of `pid * B`. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofJobs (KernelDSL.commutedKernel p) (jobs p)]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.KldivCompute.RoundedFP
