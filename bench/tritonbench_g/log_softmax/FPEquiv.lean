import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.log_softmax.Proofs.IndexEquivalence
import bench.tritonbench_g.log_softmax.IO

/-! Public rounded-real FP equivalence for the log-softmax forward and backward kernels
and their index-commuted candidates over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.LogSoftmax.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The flat input (and, backward, the gradient) and the flat output. -/
def io (direction : Direction) (M N K BM C : Nat) : ProgramIO Ext Ext :=
  windows (IO.grid direction id id Exact.back Bool.false M N K BM C)

/-- The existing forward condition: a positive column-block count. -/
def admissible (direction : Direction) (M N K BM C : Nat) (_xs : (io direction M N K BM C).Inputs) : Prop :=
  match direction with
  | .forward => 0 < C
  | .backward => True
end IO.FP

section
variable (direction : Direction) (M N K BM C : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io direction M N K BM C) (IO.FP.admissible direction M N K BM C) where
  launches := fun _ => [.ofInvocations (KernelGrid.program direction Bool.false M N K BM C)
      (IO.schedule direction Exact.back Bool.false M N K BM C)]
  outputPrecision := ((IO.FP.io direction M N K BM C).outputs.map (·.dtype))

/-- The candidate commutes the integer index multiplication. -/
def candidate : RoundedKernelPair.Program (IO.FP.io direction M N K BM C) (IO.FP.admissible direction M N K BM C) where
  launches := fun _ => [.ofInvocations (KernelGrid.program direction Bool.true M N K BM C)
      (IO.schedule direction Exact.back Bool.true M N K BM C)]
  outputPrecision := ((IO.FP.io direction M N K BM C).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original direction M N K BM C ≡[R] candidate direction M N K BM C

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem direction M N K BM C R

end

end
end VeriTile.Bench.Repairs.LogSoftmax.RoundedFP
