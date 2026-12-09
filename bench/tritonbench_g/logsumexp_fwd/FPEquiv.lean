import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.logsumexp_fwd.Proofs.PairIO

/-! Public rounded-real FP equivalence for the block logsumexp forward kernel and its
optimized candidate over the complete row/block grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.LogsumexpFwd.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Program `j` of the row/block grid with the runtime `scale` argument. -/
def job (a : RawKernel.Geometry) (scale : Ext) (j : Nat) : Invocation Ext where
  kernel := logsumexp_fwd_kernel "input" "scratch" a.columns a.block a.hasScale
  backend := Exact.back
  arguments := [⟨"scale", .real, [], fun _ => scale⟩]
  pids := fun ax => if ax = 0 then j / a.blocks else if ax = 1 then j % a.blocks else 0

/-- Every program of the row/block grid. -/
def jobs (a : RawKernel.Geometry) (scale : Ext) : List (Invocation Ext) :=
  (List.range (a.rows * a.blocks)).map (job a scale)

namespace IO.FP
/-- The row-major input matrix and the per-block scratch results. -/
def io (a : RawKernel.Geometry) (_scale : Ext) : ProgramIO Ext Ext :=
  windows { Interface.memory Ext a with
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- No condition beyond the geometry's positive block. -/
def admissible (a : RawKernel.Geometry) (scale : Ext) (_xs : (io a scale).Inputs) : Prop :=
  True
end IO.FP

section
variable (a : RawKernel.Geometry) (scale : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io a scale) (IO.FP.admissible a scale) where
  launches := fun _ => [.ofInvocations (logsumexp_fwd_kernel "input" "scratch" a.columns a.block a.hasScale)
      (jobs a scale)]
  outputPrecision := ((IO.FP.io a scale).outputs.map (·.dtype))

/-- The optimized candidate kernel. -/
def candidate : RoundedKernelPair.Program (IO.FP.io a scale) (IO.FP.admissible a scale) where
  launches := fun _ => [.ofInvocations
      (logsumexp_fwd_kernel_optimizedKernel "input" "scratch" a.columns a.block a.hasScale)
      (jobs a scale)]
  outputPrecision := ((IO.FP.io a scale).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original a scale ≡[R] candidate a scale

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem a scale R

end

end
end VeriTile.Bench.Repairs.LogsumexpFwd.RoundedFP
