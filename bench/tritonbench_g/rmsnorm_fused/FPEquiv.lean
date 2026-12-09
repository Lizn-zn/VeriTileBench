import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.rmsnorm_fused.Proofs.SourcePair
import bench.tritonbench_g.rmsnorm_fused.IO

/-! Public rounded-real FP equivalence for the fused RMSNorm forward kernel and its
output-address-commuted candidate over the complete row grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RmsnormFused.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every row program, with the runtime `eps` argument and the grid size. -/
def jobs (shape : Shape) (eps : Ext) : List (Invocation Ext) :=
  shape.grid.map (Interface.invocation Exact.back shape eps)

namespace IO.FP
/-- The X rows and weight, and the Y rows. -/
def io (shape : Shape) : ProgramIO Ext Ext :=
  ofMemory (Interface.memory Ext shape)

/-- No condition: the old theorem holds for all regions and sizes. -/
def admissible (shape : Shape) (_xs : (io shape).Inputs) : Prop :=
  True
end IO.FP

section
variable (shape : Shape) (eps : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io shape) (IO.FP.admissible shape) where
  launches := fun _ => [.ofInvocations (rms_norm_fwd_fusedKernel "X" "Y" "W" shape.width shape.block)
      (jobs shape eps)]
  outputPrecision := ((IO.FP.io shape).outputs.map (·.dtype))

/-- The candidate writes `N*row` instead of `row*N` in the output pointer. -/
def candidate : RoundedKernelPair.Program (IO.FP.io shape) (IO.FP.admissible shape) where
  launches := fun _ => [.ofInvocations
      (rms_norm_fwd_fused_index_commutedKernel "X" "Y" "W" shape.width shape.block)
      (jobs shape eps)]
  outputPrecision := ((IO.FP.io shape).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original shape eps ≡[R] candidate shape eps

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem shape eps R

end

end
end VeriTile.Bench.Repairs.RmsnormFused.RoundedFP
