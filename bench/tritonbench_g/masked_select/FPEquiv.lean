import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.masked_select.Proofs.PublicIO

/-! Public rounded-real FP equivalence for the masked-select kernel under two autotune
configurations, each over its complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MaskedSelect.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.MaskedSelect
open TypedCopy
open Whole
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The payload, Boolean selection and inclusive prefix-count inputs, and the
selected output prefix. -/
def io (p : Parameters) (_left _right : Config) : ProgramIO Ext Ext :=
  windows (IO.selectionIO Exact.back p _left)

/-- The existing conditions: both configurations are listed, the regions are
separate, and the prefix-count input matches the selection. -/
def admissible (p : Parameters) (left right : Config) (xs : (io p left right).Inputs) : Prop :=
  left ∈ configs ∧ right ∈ configs ∧ KernelSeparate p ∧ IO.Prefixes p xs
end IO.FP

section
variable (p : Parameters) (left right : Config)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p left right) (IO.FP.admissible p left right) where
  launches := fun _ => [.ofInvocations (kernel {p with width := left.width}) (IO.schedule Exact.back p left)]
  outputPrecision := ((IO.FP.io p left right).outputs.map (·.dtype))

/-- The same kernel under the other autotune configuration (block width and grid). -/
def candidate : RoundedKernelPair.Program (IO.FP.io p left right) (IO.FP.admissible p left right) where
  launches := fun _ => [.ofInvocations (kernel {p with width := right.width}) (IO.schedule Exact.back p right)]
  outputPrecision := ((IO.FP.io p left right).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p left right ≡[R] candidate p left right

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p left right R

end

end
end VeriTile.Bench.Repairs.MaskedSelect.RoundedFP
