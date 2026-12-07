import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.token_softmax_bloom.Proofs.KernelRewrite
import bench.tritonbench_g.token_softmax_bloom.IO

/-! Public rounded-real FP equivalence for the Bloom token-softmax kernel and its
index-commuted candidate over a host work list.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.TokenSoftmaxBloom.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.TokenSoftmaxLlama.Strided
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The start and length metadata and input rows of every listed program, and
their output rows. -/
def io (p : Parameters) (work : List Grid.PID) : ProgramIO Ext Ext :=
  windows (SoftmaxIO.io Exact.back id p (fun _ => id) work)

/-- Nonnegative metadata and distinct active output cells across the work list, so
that the programs' order does not matter. -/
def admissible (p : Parameters) (work : List Grid.PID) (xs : (io p work).Inputs) : Prop :=
  SoftmaxIO.Unique p work xs
end IO.FP

section
variable (p : Parameters) (work : List Grid.PID)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p work) (IO.FP.admissible p work) where
  launches := fun _ => [.ofInvocations (kernel .fp32 p) (work.map (SoftmaxIO.invocation Exact.back p))]
  outputPrecision := ((IO.FP.io p work).outputs.map (·.dtype))

/-- The candidate commutes its one integer metadata-address product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p work) (IO.FP.admissible p work) where
  launches := fun _ => [.ofInvocations (KernelRewrite.candidateKernel p)
      (work.map (SoftmaxIO.invocation Exact.back p))]
  outputPrecision := ((IO.FP.io p work).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p work ≡[R] candidate p work

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p work R

end

end
end VeriTile.Bench.Repairs.TokenSoftmaxBloom.RoundedFP
