import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.index_select_bwd.Proofs.Adaptive

/-! Public rounded-real FP equivalence for the index-select backward accumulation and
its adaptive-tail candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.IndexSelectBwd.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- A placeholder addition; only the memory layout is used. -/
private def anyAdd : Ext → Ext → Ext := fun _ _ => default

namespace IO.FP
/-- The destination and incoming gradient rows, and the accumulated destination row. -/
def io (p : Launch) : ProgramIO Ext Ext :=
  windows (Interface.programIO Exact.back anyAdd p)

/-- The existing unit-stride, single-block and small-count conditions. -/
def admissible (p : Launch) (_xs : (io p).Inputs) : Prop :=
  p.stride = 1 ∧ p.count ≤ p.block ∧ p.count ≤ 512
end IO.FP

section
variable (p : Launch)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofJobs (index_select_cat_bwd_repaired_kernel p) [Interface.invocation Exact.back anyAdd p]]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate specializes the tail adaptively. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofJobs (Interface.adaptiveInvocation Exact.back anyAdd p).kernel [Interface.invocation Exact.back anyAdd p]]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.IndexSelectBwd.RoundedFP
