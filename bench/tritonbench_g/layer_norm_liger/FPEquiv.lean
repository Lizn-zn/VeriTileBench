import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.layer_norm_liger.IO

/-! Public rounded-real FP equivalence for one row program of the Liger layer-norm
forward and backward kernels and their related candidates.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.LayerNormLiger.Kernel.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.LayerNormLiger
open LayerIO
open VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages (SumPrimitive)
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- A placeholder sum primitive; only the invocation's program ids are used. -/
private def anySum : SumPrimitive Ext := ⟨fun _ _ _ _ _ _ => defaultValue _⟩

namespace IO.FP
/-- Forward: one row of X, weight and bias; that row of Y and its mean and rstd.
Backward: the row windows of the backward kernel. -/
def io (p : Forward.Parameters) (q : Backward.Parameters) (pid : Nat) (backward : Bool) : ProgramIO Ext Ext :=
  if backward then ofMemory (bMemory Ext q pid) else ofMemory (fMemory Ext p pid)

/-- No discrete input condition beyond the shapes. -/
def admissible (p : Forward.Parameters) (q : Backward.Parameters) (pid : Nat) (backward : Bool) (_xs : (io p q pid backward).Inputs) : Prop :=
  True
end IO.FP

section
variable (p : Forward.Parameters) (q : Backward.Parameters) (pid : Nat)

/-- The forward source at program `pid`. -/
def originalForward : RoundedKernelPair.Program (IO.FP.io p q pid Bool.false) (IO.FP.admissible p q pid Bool.false) where
  launches := fun _ => [.ofJobs (Forward.kernel p) [fInvocation Exact.back anySum p pid]]
  outputPrecision := ((IO.FP.io p q pid Bool.false).outputs.map (·.dtype))

/-- The forward candidate evaluates the centered vector once. -/
def candidateForward : RoundedKernelPair.Program (IO.FP.io p q pid Bool.false) (IO.FP.admissible p q pid Bool.false) where
  launches := fun _ => [.ofJobs (Forward.candidateKernel p) [fInvocation Exact.back anySum p pid]]
  outputPrecision := ((IO.FP.io p q pid Bool.false).outputs.map (·.dtype))

/-- The backward source at program `pid`. -/
def originalBackward : RoundedKernelPair.Program (IO.FP.io p q pid Bool.true) (IO.FP.admissible p q pid Bool.true) where
  launches := fun _ => [.ofJobs (Backward.kernel q) [bInvocation Exact.back anySum q pid]]
  outputPrecision := ((IO.FP.io p q pid Bool.true).outputs.map (·.dtype))

/-- The backward candidate hoists the column-count conversion out of the row loop. -/
def candidateBackward : RoundedKernelPair.Program (IO.FP.io p q pid Bool.true) (IO.FP.admissible p q pid Bool.true) where
  launches := fun _ => [.ofJobs (Backward.candidateKernel q) [bInvocation Exact.back anySum q pid]]
  outputPrecision := ((IO.FP.io p q pid Bool.true).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemForward (R : Rules) : Prop :=
  originalForward p q pid ≡[R] candidateForward p q pid

abbrev inequivalenceProblemForward (R : Rules) : Prop := ¬ equivalenceProblemForward p q pid R

def equivalenceProblemBackward (R : Rules) : Prop :=
  originalBackward p q pid ≡[R] candidateBackward p q pid

abbrev inequivalenceProblemBackward (R : Rules) : Prop := ¬ equivalenceProblemBackward p q pid R

end

end
end VeriTile.Bench.Repairs.LayerNormLiger.Kernel.RoundedFP
