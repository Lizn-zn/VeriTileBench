import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.l2_norm_triton1.Proofs.Support.PairIO
import bench.tritonbench_g.l2_norm_triton1.Proofs.GridIO

/-! Public rounded-real FP equivalence for the L2-normalization forward kernel and its
index-commuted candidate over the complete row grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.L2NormTriton1.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The X rows and the normalized rows. -/
def io (rows N B : Nat) (eps : Ext) : ProgramIO Ext Ext :=
  windows (GridIO.gridIO Exact.back rows N B eps)

/-- No condition beyond the call. -/
def admissible (rows N B : Nat) (eps : Ext) (_xs : (io rows N B eps).Inputs) : Prop :=
  True
end IO.FP

section
variable (rows N B : Nat) (eps : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io rows N B eps) (IO.FP.admissible rows N B eps) where
  launches := fun _ => [.ofInvocations (source N B) (GridIO.schedule Exact.back rows N B eps)]
  outputPrecision := ((IO.FP.io rows N B eps).outputs.map (·.dtype))

/-- The candidate commutes the integer row product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io rows N B eps) (IO.FP.admissible rows N B eps) where
  launches := fun _ => [.ofInvocations (indexCommuted N B) (GridIO.schedule Exact.back rows N B eps)]
  outputPrecision := ((IO.FP.io rows N B eps).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original rows N B eps ≡[R] candidate rows N B eps

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem rows N B eps R

end

end
end VeriTile.Bench.Repairs.L2NormTriton1.RoundedFP
