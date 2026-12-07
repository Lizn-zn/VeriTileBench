import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.adam_update_triton.IO

/-! Public rounded-real FP equivalence for the Lion update and its commuted
momentum addition. Both sides launch the actual source over the complete grid
with the four runtime FP32 scalars. The earlier model-specific specification is
preserved in Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.AdamUpdateTriton.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.AdamUpdateTriton
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The complete `P`, `G` and `M` arrays of `n` elements; `P` and `M` are
updated in place. -/
def io (n : Nat) : ProgramIO Ext Ext :=
  { Interface.memory Ext n n 0 with
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- No discrete input condition beyond the shapes. -/
def admissible (n : Nat) (_vals : (io n).Inputs) : Prop := True
end IO.FP

/-- The four runtime FP32 scalars, bound before the source body. -/
def arguments (params : Scalars Ext) : List (RegisterBinding Ext) :=
  [⟨"lr", .real, [], fun _ => params.lr⟩, ⟨"wd", .real, [], fun _ => params.wd⟩,
   ⟨"beta1", .real, [], fun _ => params.beta1⟩, ⟨"beta2", .real, [], fun _ => params.beta2⟩]

section
variable (params : Scalars Ext) (total n B : Nat)

def original : RoundedKernelPair.Program (IO.FP.io n) (IO.FP.admissible n) where
  launches := fun _ => [.grid (source total n B) ((n + B - 1) / B) (arguments params)]
  outputPrecision := [.real, .real]

/-- The candidate computes `grad + diff*beta2` in place of `diff*beta2 + grad`. -/
def candidate : RoundedKernelPair.Program (IO.FP.io n) (IO.FP.admissible n) where
  launches := fun _ => [.grid (commutedSource total n B) ((n + B - 1) / B) (arguments params)]
  outputPrecision := [.real, .real]

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original params total n B ≡[R] candidate params total n B

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem params total n B R
end

end
end VeriTile.Bench.Repairs.AdamUpdateTriton.RoundedFP
