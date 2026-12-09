import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.fused_activation.Proofs.Rewrite

/-! Public rounded-real FP equivalence for the fused add-multiply activation kernel
and its commuted-addition candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FusedActivation.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The kernel call's regions: `input` is updated in place, `bias` is read
cyclically with period `W`. -/
def parameters (N B : Nat) : Parameters := ⟨"input", "bias", "x", N, B⟩

namespace IO.FP
/-- The `input`, cyclic `bias` and `x` tensors, and `input` updated in place. -/
def io (W N : Nat) : ProgramIO Ext Ext :=
  flat [⟨.real, [N], "input"⟩, ⟨.real, [W], "bias"⟩, ⟨.real, [N], "x"⟩]
    [⟨.real, [N], "input"⟩] ["input", "bias", "x"]

/-- No condition beyond the call shape. -/
def admissible (W N : Nat) (_xs : (io W N).Inputs) : Prop :=
  True
end IO.FP

section
variable (W N B : Nat) (a : Bool)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io W N) (IO.FP.admissible W N) where
  launches := fun _ => [.grid (candidateKernel (parameters N B) W (1/2) a) ((N + B - 1) / B)]
  outputPrecision := ((IO.FP.io W N).outputs.map (·.dtype))

/-- The candidate commutes the outer addition. -/
def candidate : RoundedKernelPair.Program (IO.FP.io W N) (IO.FP.admissible W N) where
  launches := fun _ => [.grid (fused_add_mul_activation_commuted_kernel "x" "bias" "input" W N B (1/2) a) ((N + B - 1) / B)]
  outputPrecision := ((IO.FP.io W N).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original W N B a ≡[R] candidate W N B a

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem W N B a R

end

end
end VeriTile.Bench.Repairs.FusedActivation.RoundedFP
