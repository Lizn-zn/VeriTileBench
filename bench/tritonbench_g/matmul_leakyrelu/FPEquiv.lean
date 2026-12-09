import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.matmul_leakyrelu.IO

/-! Public rounded-real FP equivalence for the matmul + leaky-ReLU kernel with separate
dot and add and its live-accumulator dot candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MatmulLeakyrelu.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.MatmulLeakyrelu
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Program `pid` of the complete grid, with the grid size installed. -/
def job (kernel : ComputeKernel) (p : KernelInterface.Parameters) (pid : Nat) :
    Invocation Ext where
  kernel := kernel
  backend := Exact.back
  pids := fun ax => if ax = 0 then pid else 0
  numPids := some (fun ax => if ax = 0 then Whole.programs p.request else 1)

/-- Every program of the complete grid. -/
def jobs (kernel : ComputeKernel) (p : KernelInterface.Parameters) : List (Invocation Ext) :=
  (List.range (Whole.programs p.request)).map (job kernel p)

namespace IO.FP
/-- The A and B matrices and the C output matrix. -/
def io (p : KernelInterface.Parameters) : ProgramIO Ext Ext :=
  ofMemory (Interface.memoryIO Ext p)

/-- The existing condition: C is a separate buffer from A and B. -/
def admissible (p : KernelInterface.Parameters) (_xs : (io p).Inputs) : Prop :=
  p.C ≠ p.A ∧ p.C ≠ p.B
end IO.FP

section
variable (p : KernelInterface.Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofInvocations (Whole.kernel p.request) (jobs (Whole.kernel p.request) p)]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate accumulates the dot product into the live accumulator. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofInvocations (Whole.contractedKernel p.request)
      (jobs (Whole.contractedKernel p.request) p)]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.MatmulLeakyrelu.KernelOnly.RoundedFP
