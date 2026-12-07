import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.chunk_delta_fwd.Proofs.PairCorrect

/-! Public rounded-real FP equivalence for the chunked delta-rule forward kernel and
its address-folded candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open ChunkDeltaFwd
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- A placeholder dot backend; only the memory layout and program ids are used. -/
private def anyDot : VeriTile.Bench.Repairs.ChunkGlaFwd.FPOutput.DotPrimitive Ext :=
  ⟨fun _ _ _ _ _ _ _ _ _ _ _ => fun _ => defaultValue _⟩

/-- Every program of the complete grid. -/
def jobs (p : Parameters) : List (Invocation Ext) :=
  (grid p).map (Interface.invocation Exact.back anyDot p)

namespace IO.FP
/-- The key, weight, value and optional initial-state tensors, and the history,
corrected-value and optional final-state outputs. -/
def io (p : Parameters) : ProgramIO Ext Ext :=
  windows (Interface.io Exact.back anyDot p [] id id)

/-- The existing shape condition. -/
def admissible (p : Parameters) (_xs : (io p).Inputs) : Prop :=
  Geometry.ShapeValid p
end IO.FP

section
variable (p : Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofJobs (kernel p) (jobs p)]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate folds the state and history address products. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofJobs (chunk_delta_rule_fwd_kernel_h_address_foldKernel p) (jobs p)]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
