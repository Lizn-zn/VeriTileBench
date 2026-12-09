import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.matmul_kernel.IO

/-! Public rounded-real FP equivalence for the tiled matrix product and its
remaining-K mask candidate over the complete two-axis grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MatmulKernel.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelSource
open KernelScalar
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- A placeholder dot backend; only the schedule's program ids are used. -/
private def anyDot : DotAcc Ext := ⟨fun _ _ _ _ _ _ _ _ _ _ _ _ _ => default⟩

/-- Every program of the complete grid. -/
def jobs (p : Config) : List (Invocation Ext) :=
  (programs p).map (PublicIO.invocation p Exact.back anyDot)

namespace IO.FP
/-- The strided `A` and `B` matrices and the strided output `C`. -/
def io (p : Config) : ProgramIO Ext Ext :=
  windows (PublicIO.io p Exact.back anyDot)

/-- The existing configuration condition. -/
def admissible (p : Config) (_xs : (io p).Inputs) : Prop :=
  p.Valid
end IO.FP

section
variable (p : Config)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofJobs (KernelSource.source p) (jobs p)]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate masks the K tail with the remaining-K count. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofJobs (remaining p) (jobs p)]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.MatmulKernel.RoundedFP
