import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.l2_norm_bwd.Proofs.ProgramPair

/-! Public rounded-real FP equivalence for the L2-norm backward kernel and its
row-index-commuted candidate over the complete row grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.L2NormBwd.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The X and DY rows and the DX rows. -/
def io (layout : Strides) (rows N block : Nat) (eps : Ext) : ProgramIO Ext Ext :=
  windows (FPEquiv.originalIO Exact.back layout rows N block eps)

/-- The existing single-block and distinct-output conditions. -/
def admissible (layout : Strides) (rows N block : Nat) (eps : Ext) (_xs : (io layout rows N block eps).Inputs) : Prop :=
  N ≤ block ∧ PublicIO.OutputUnique layout rows N
end IO.FP

section
variable (layout : Strides) (rows N block : Nat) (eps : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io layout rows N block eps) (IO.FP.admissible layout rows N block eps) where
  launches := fun _ => [.ofInvocations (source layout N block) (PublicIO.schedule Exact.back layout rows N block eps)]
  outputPrecision := ((IO.FP.io layout rows N block eps).outputs.map (·.dtype))

/-- The candidate commutes the three integer row products. -/
def candidate : RoundedKernelPair.Program (IO.FP.io layout rows N block eps) (IO.FP.admissible layout rows N block eps) where
  launches := fun _ => [.ofInvocations (L2NormBwd.indexCommuted layout N block)
      (PublicIO.schedule Exact.back layout rows N block eps)]
  outputPrecision := ((IO.FP.io layout rows N block eps).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original layout rows N block eps ≡[R] candidate layout rows N block eps

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem layout rows N block eps R

end

end
end VeriTile.Bench.Repairs.L2NormBwd.RoundedFP
