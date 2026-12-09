import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.parallel_attention.Proofs.Support.PairIO

/-! Public rounded-real FP equivalence for the parallel rebased attention forward
and backward kernels and their fused candidates.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ParallelAttentionKernel.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.ParallelAttention
open IOData
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every forward program, launched together. -/
def forwardJobs (shape : Shape) (scale : ℝ) : List (Invocation Ext) :=
  (programs shape 128).map
    (IOData.forwardJob Exact.back ⟨fun _ _ _ _ _ _ _ _ _ => default⟩ shape scale)

/-- For every backward program, its query stage and then its key/value stage,
each with the program's tile indices fixed in the stage source. -/
def backwardStages (shape : Shape) (scale : ℝ)
    (query : Program shape 64 → Invocation Ext) : List (Invocation Ext) :=
  (programs shape 64).flatMap fun p =>
    [query p, IOData.keyValueJob Exact.back ⟨fun _ _ _ _ _ _ _ _ _ => default⟩ shape scale p]

namespace IO.FP
/-- The query, key, value (and, backward, output-gradient and normalizer-gradient)
tensors and the outputs of the selected direction. -/
def io (direction : Direction) (shape : Shape) : ProgramIO Ext Ext :=
  ofMemory (memory Ext direction shape)

/-- No discrete input condition beyond the shapes. -/
def admissible (direction : Direction) (shape : Shape) (_xs : (io direction shape).Inputs) : Prop :=
  True
end IO.FP

section
variable (shape : Shape) (scale : ℝ)

/-- The forward source over its complete grid. -/
def originalForward : RoundedKernelPair.Program (IO.FP.io .forward shape) (IO.FP.admissible .forward shape) where
  launches := fun _ => [.ofJobs (forwardKernel (forwardConfig shape scale)) (forwardJobs shape scale)]
  outputPrecision := ((IO.FP.io .forward shape).outputs.map (·.dtype))

/-- The forward candidate fuses the score computation. -/
def candidateForward : RoundedKernelPair.Program (IO.FP.io .forward shape) (IO.FP.admissible .forward shape) where
  launches := fun _ => [.ofJobs (Fused.forward (forwardConfig shape scale)) (forwardJobs shape scale)]
  outputPrecision := ((IO.FP.io .forward shape).outputs.map (·.dtype))

/-- The backward source: the query and key/value stages of every program in turn. -/
def originalBackward : RoundedKernelPair.Program (IO.FP.io .backward shape) (IO.FP.admissible .backward shape) where
  launches := fun _ => KernelLaunch.each (backwardStages shape scale
    (IOData.queryJob Exact.back ⟨fun _ _ _ _ _ _ _ _ _ => default⟩ shape scale))
  outputPrecision := ((IO.FP.io .backward shape).outputs.map (·.dtype))

/-- The backward candidate fuses the score computation of the query stage. -/
def candidateBackward : RoundedKernelPair.Program (IO.FP.io .backward shape) (IO.FP.admissible .backward shape) where
  launches := fun _ => KernelLaunch.each (backwardStages shape scale
    (Fused.queryJob Exact.back ⟨fun _ _ _ _ _ _ _ _ _ => default⟩ shape scale))
  outputPrecision := ((IO.FP.io .backward shape).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemForward (R : Rules) : Prop :=
  originalForward shape scale ≡[R] candidateForward shape scale

abbrev inequivalenceProblemForward (R : Rules) : Prop := ¬ equivalenceProblemForward shape scale R

def equivalenceProblemBackward (R : Rules) : Prop :=
  originalBackward shape scale ≡[R] candidateBackward shape scale

abbrev inequivalenceProblemBackward (R : Rules) : Prop := ¬ equivalenceProblemBackward shape scale R

end

end
end VeriTile.Bench.Repairs.ParallelAttentionKernel.RoundedFP
