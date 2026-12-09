import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.flash_attn.Proofs.PairEquivalence

/-! Public rounded-real FP equivalence for the flash-attention forward kernel and its
head-offset-normalized candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FlashAttnScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open FlashAttn
open FlashAttn.ActualSource
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Program `job`, with fresh registers, the runtime `sm_scale` and the grid size. -/
def job (kernel : ComputeKernel) (x : Layout) (scale : Ext) (job : ActualSource.Program) :
    Invocation Ext where
  kernel := kernel
  backend := Exact.back
  arguments := [⟨"sm_scale", .real, [], fun _ => scale⟩]
  clearRegisters := Bool.true
  pids := fun ax => if ax = 0 then job.1 else if ax = 1 then job.2 else 0
  numPids := some (fun ax => if ax = 0 then (x.shape.length + 127) / 128
    else if ax = 1 then x.shape.batches * x.shape.heads else 1)

/-- Every program of the complete grid. -/
def jobs (kernel : ComputeKernel) (x : Layout) (scale : Ext) : List (Invocation Ext) :=
  (programs (parameters x)).map (job kernel x scale)

namespace IO.FP
/-- The Q, K and V tensors, and the O and L outputs. -/
def io (x : Layout) : ProgramIO Ext Ext :=
  ofMemory (PublicIO.memory Ext x)

/-- No condition: the old theorem holds for every layout. -/
def admissible (x : Layout) (_xs : (io x).Inputs) : Prop :=
  True
end IO.FP

section
variable (x : Layout) (scale : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io x) (IO.FP.admissible x) where
  launches := fun _ => [.ofInvocations (ActualSource.kernel (parameters x))
      (jobs (ActualSource.kernel (parameters x)) x scale)]
  outputPrecision := ((IO.FP.io x).outputs.map (·.dtype))

/-- The candidate normalizes the integer head offsets. -/
def candidate : RoundedKernelPair.Program (IO.FP.io x) (IO.FP.admissible x) where
  launches := fun _ => [.ofInvocations (ActualSource.indexCommuted (parameters x))
      (jobs (ActualSource.indexCommuted (parameters x)) x scale)]
  outputPrecision := ((IO.FP.io x).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original x scale ≡[R] candidate x scale

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem x scale R

end

end
end VeriTile.Bench.Repairs.FlashAttnScalarABIChecked.RoundedFP
