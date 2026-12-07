import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.matmul_triton_autotune.Proofs.Support.EquivIO

/-! Public rounded-real FP equivalence for the autotuned matmul kernel and its
integer-index-commuted candidate over the complete selected grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Repair.Kernel.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Whole
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Program `pid` of the complete grid, with the grid size installed. -/
def job (kernel : ComputeKernel) (g : Geometry) (pid : Nat) : Invocation Ext where
  kernel := kernel
  backend := Exact.back
  pids := fun ax => if ax = 0 then pid else 0
  numPids := some (fun ax => if ax = 0 then programs g.request else 1)

/-- Every program of the complete grid. -/
def jobs (kernel : ComputeKernel) (g : Geometry) : List (Invocation Ext) :=
  (List.range (programs g.request)).map (job kernel g)

namespace IO.FP
/-- The strided A and B matrices and the C output matrix. -/
def io (g : Geometry) : ProgramIO Ext Ext :=
  ofMemory (Interface.memory Ext g)

/-- No condition: the old theorem holds for every geometry. -/
def admissible (g : Geometry) (_xs : (io g).Inputs) : Prop :=
  True
end IO.FP

section
variable (g : Geometry)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io g) (IO.FP.admissible g) where
  launches := fun _ => [.ofInvocations (FPValue.source g.request.parameters .single)
      (jobs (FPValue.source g.request.parameters .single) g)]
  outputPrecision := ((IO.FP.io g).outputs.map (·.dtype))

/-- The candidate commutes the integer product counting programs per group. -/
def candidate : RoundedKernelPair.Program (IO.FP.io g) (IO.FP.admissible g) where
  launches := fun _ => [.ofInvocations (sourceKernel g.request) (jobs (sourceKernel g.request) g)]
  outputPrecision := ((IO.FP.io g).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original g ≡[R] candidate g

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem g R

end

end
end VeriTile.Bench.TritonBenchG.MatmulTritonAutotune.Repair.Kernel.RoundedFP
