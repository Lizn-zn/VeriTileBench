import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.chunked_cumsum_fwd.Proofs.PairIO

/-! Public rounded-real FP equivalence for the chunked cumulative-sum forward kernel and
its scale-first candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ChunkedCumsumFwd.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Kernel
open Kernel.Scalar
open Kernel.Math
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Program `l` of the grid, with the runtime `dt_min` and `dt_max` arguments. -/
def job (c : Geometry) (hasBias useSoftplus : Bool) (lower upper : Ext) (l : Launch) :
    Invocation Ext where
  kernel := kernel c hasBias useSoftplus
  backend := Exact.back
  arguments := [⟨"dt_min", .real, [], fun _ => lower⟩, ⟨"dt_max", .real, [], fun _ => upper⟩]
  pids := fun ax => if ax = 0 then l.batch else if ax = 1 then l.chunk
    else if ax = 2 then l.head else 0

/-- Every program of the complete grid. -/
def jobs (c : Geometry) (hasBias useSoftplus : Bool) (lower upper : Ext) :
    List (Invocation Ext) :=
  c.grid.map (job c hasBias useSoftplus lower upper)

namespace IO.FP
/-- The dt, rate and optional bias inputs, and the prepared dt and chunk-sum outputs. -/
def io (c : Geometry) (hasBias : Bool) : ProgramIO Ext Ext :=
  ofMemory (Interface.memory Ext c hasBias)

/-- The existing condition: every size fits in a signed 64-bit integer. -/
def admissible (c : Geometry) (hasBias : Bool) (_xs : (io c hasBias).Inputs) : Prop :=
  Sizes c
end IO.FP

section
variable (c : Geometry) (hasBias useSoftplus : Bool) (lower upper : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c hasBias) (IO.FP.admissible c hasBias) where
  launches := fun _ => [.ofInvocations (kernel c hasBias useSoftplus) (jobs c hasBias useSoftplus lower upper)]
  outputPrecision := ((IO.FP.io c hasBias).outputs.map (·.dtype))

/-- The candidate applies the scale first. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c hasBias) (IO.FP.admissible c hasBias) where
  launches := fun _ => [.ofInvocations (PairSource.candidateKernel c hasBias useSoftplus)
      (jobs c hasBias useSoftplus lower upper)]
  outputPrecision := ((IO.FP.io c hasBias).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c hasBias useSoftplus lower upper ≡[R] candidate c hasBias useSoftplus lower upper

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c hasBias useSoftplus lower upper R

end

end
end VeriTile.Bench.Repairs.ChunkedCumsumFwd.RoundedFP
