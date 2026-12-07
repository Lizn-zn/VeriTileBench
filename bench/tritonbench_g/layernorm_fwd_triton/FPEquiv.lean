import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.layernorm_fwd_triton.Proofs.Support.PairIO

/-! Public rounded-real FP equivalence for the strided LayerNorm forward kernel and its
candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.LayernormFwdTriton.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Address
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The strided X rows and weight, and the Y rows. -/
def io (shape : Shape) (st : Strides) (eps : Ext) : ProgramIO Ext Ext :=
  windows (KernelPublicIO.io Exact.back shape st eps)

/-- The existing distinct-output-address condition. -/
def admissible (shape : Shape) (st : Strides) (eps : Ext) (_xs : (io shape st eps).Inputs) : Prop :=
  Function.Injective (fun q : Coordinate shape => yOffset st q.1 q.2.val)
end IO.FP

section
variable (shape : Shape) (st : Strides) (eps : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io shape st eps) (IO.FP.admissible shape st eps) where
  launches := fun _ => [.ofInvocations (Source.kernel (Source.parameters st shape.columns))
      ((Source.programs shape).map (KernelPublicIO.invocation Exact.back shape st eps))]
  outputPrecision := ((IO.FP.io shape st eps).outputs.map (·.dtype))

/-- The candidate's address computation differs. -/
def candidate : RoundedKernelPair.Program (IO.FP.io shape st eps) (IO.FP.admissible shape st eps) where
  launches := fun _ => [.ofInvocations (Source.candidateKernel (Source.parameters st shape.columns))
      ((Source.programs shape).map (KernelPublicIO.invocation Exact.back shape st eps))]
  outputPrecision := ((IO.FP.io shape st eps).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original shape st eps ≡[R] candidate shape st eps

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem shape st eps R

end

end
end VeriTile.Bench.Repairs.LayernormFwdTriton.RoundedFP
