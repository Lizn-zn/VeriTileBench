import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.kldiv_triton.IO

/-! Public rounded-real FP equivalence for the KL-divergence forward and backward
kernels and their signed output-address product candidates over every row.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.KldivTriton.Kernel.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.KldivTriton
open VeriTile.Bench.Repairs.KldivTriton.Kernel
open VeriTile.Bench.TritonBenchG.KldivTriton.FullMath (outputCount)
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- A placeholder tile model; only the memory layout of the interfaces is used. -/
private def anyModel : Tile.Model Ext :=
  { alg := { Exact.back with compareEq := fun _ _ => some fun _ _ => Bool.false }
    eq := fun _ _ => Bool.false
    eq_ok := rfl }

/-- The selected KL kernel. -/
inductive Pass
  | forward
  | backward

namespace IO.FP
/-- Forward: predictions and targets, and the elementwise or per-row loss.
Backward: targets and the full input derivative. Row strides are `sy`, `st` and `so`. -/
def io (rows sy st so N B : Nat) (red : Nat) (pass : Pass) : ProgramIO Ext Ext :=
  match pass with
  | .forward => windows (IO.forward anyModel rows sy st so N B Bool.false red [])
  | .backward => windows (IO.backward anyModel rows so st N B Bool.false [])

/-- The existing conditions: a positive block and injective output row addresses. -/
def admissible (rows sy st so N B : Nat) (red : Nat) (pass : Pass) (_xs : (io rows sy st so N B red pass).Inputs) : Prop :=
  0 < B ∧ match pass with
    | .forward => Function.Injective (IO.rowAddress (rows := rows) (columns := outputCount N B red) so)
    | .backward => Function.Injective (IO.rowAddress (rows := rows) (columns := N) so)
end IO.FP

section
variable (rows sy st so N B : Nat) (flag : Bool) (red : Nat)

/-- The forward source, one program per row. -/
def originalForward : RoundedKernelPair.Program (IO.FP.io rows sy st so N B red .forward) (IO.FP.admissible rows sy st so N B red .forward) where
  launches := fun _ => [.grid (forwardSource sy st so N B flag red) rows]
  outputPrecision := ((IO.FP.io rows sy st so N B red .forward).outputs.map (·.dtype))

/-- The forward candidate uses the signed output-address product. -/
def candidateForward : RoundedKernelPair.Program (IO.FP.io rows sy st so N B red .forward) (IO.FP.admissible rows sy st so N B red .forward) where
  launches := fun _ => [.grid (forwardCandidateSource sy st so N B flag red) rows]
  outputPrecision := ((IO.FP.io rows sy st so N B red .forward).outputs.map (·.dtype))

/-- The backward source, one program per row. -/
def originalBackward : RoundedKernelPair.Program (IO.FP.io rows sy st so N B red .backward) (IO.FP.admissible rows sy st so N B red .backward) where
  launches := fun _ => [.grid (backwardSource so st N B flag) rows]
  outputPrecision := ((IO.FP.io rows sy st so N B red .backward).outputs.map (·.dtype))

/-- The backward candidate uses the signed output-address product. -/
def candidateBackward : RoundedKernelPair.Program (IO.FP.io rows sy st so N B red .backward) (IO.FP.admissible rows sy st so N B red .backward) where
  launches := fun _ => [.grid (backwardCandidateSource so st N B flag) rows]
  outputPrecision := ((IO.FP.io rows sy st so N B red .backward).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemForward (R : Rules) : Prop :=
  originalForward rows sy st so N B flag red ≡[R] candidateForward rows sy st so N B flag red

abbrev inequivalenceProblemForward (R : Rules) : Prop := ¬ equivalenceProblemForward rows sy st so N B flag red R

def equivalenceProblemBackward (R : Rules) : Prop :=
  originalBackward rows sy st so N B flag red ≡[R] candidateBackward rows sy st so N B flag red

abbrev inequivalenceProblemBackward (R : Rules) : Prop := ¬ equivalenceProblemBackward rows sy st so N B flag red R

end

end
end VeriTile.Bench.Repairs.KldivTriton.Kernel.RoundedFP
