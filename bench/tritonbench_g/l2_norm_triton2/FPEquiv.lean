import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.l2_norm_triton2.IO
import bench.tritonbench_g.l2_norm_triton2.Proofs.Pair

/-! Public rounded-real FP equivalence for the L2-normalization forward and backward
kernels and their index-commuted candidates over the complete row grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.L2NormTriton2.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The X rows and the normalized rows forward; the X and DY rows and the DX rows
backward. -/
def io (backward : Bool) (rows N B : Nat) (eps : Ext) : ProgramIO Ext Ext :=
  if backward then windows (GridIO.gridIO Exact.back rows N B eps)
  else windows (L2NormTriton1.GridIO.gridIO Exact.back rows N B eps)

/-- No condition beyond the call. -/
def admissible (backward : Bool) (rows N B : Nat) (eps : Ext) (_xs : (io backward rows N B eps).Inputs) : Prop :=
  True
end IO.FP

section
variable (rows N B : Nat) (eps : Ext)

/-- The forward source. -/
def originalForward : RoundedKernelPair.Program (IO.FP.io Bool.false rows N B eps) (IO.FP.admissible Bool.false rows N B eps) where
  launches := fun _ => [.ofInvocations (L2NormTriton1.source N B) (L2NormTriton1.GridIO.schedule Exact.back rows N B eps)]
  outputPrecision := ((IO.FP.io Bool.false rows N B eps).outputs.map (·.dtype))

/-- The forward candidate commutes the integer row product. -/
def candidateForward : RoundedKernelPair.Program (IO.FP.io Bool.false rows N B eps) (IO.FP.admissible Bool.false rows N B eps) where
  launches := fun _ => [.ofInvocations (L2NormTriton1.indexCommuted N B)
      (L2NormTriton1.GridIO.schedule Exact.back rows N B eps)]
  outputPrecision := ((IO.FP.io Bool.false rows N B eps).outputs.map (·.dtype))

/-- The backward source. -/
def originalBackward : RoundedKernelPair.Program (IO.FP.io Bool.true rows N B eps) (IO.FP.admissible Bool.true rows N B eps) where
  launches := fun _ => [.ofInvocations (L2NormTriton2.backward N B) (GridIO.schedule Exact.back rows N B eps)]
  outputPrecision := ((IO.FP.io Bool.true rows N B eps).outputs.map (·.dtype))

/-- The backward candidate commutes the integer row products. -/
def candidateBackward : RoundedKernelPair.Program (IO.FP.io Bool.true rows N B eps) (IO.FP.admissible Bool.true rows N B eps) where
  launches := fun _ => [.ofInvocations (backwardCommuted N B) (GridIO.schedule Exact.back rows N B eps)]
  outputPrecision := ((IO.FP.io Bool.true rows N B eps).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemForward (R : Rules) : Prop :=
  originalForward rows N B eps ≡[R] candidateForward rows N B eps

abbrev inequivalenceProblemForward (R : Rules) : Prop := ¬ equivalenceProblemForward rows N B eps R

def equivalenceProblemBackward (R : Rules) : Prop :=
  originalBackward rows N B eps ≡[R] candidateBackward rows N B eps

abbrev inequivalenceProblemBackward (R : Rules) : Prop := ¬ equivalenceProblemBackward rows N B eps R

end

end
end VeriTile.Bench.Repairs.L2NormTriton2.RoundedFP
