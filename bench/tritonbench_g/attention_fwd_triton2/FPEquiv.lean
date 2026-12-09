import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.attention_fwd_triton2.IO

/-! Public rounded-real FP equivalence for the attention forward kernel and
its shifted candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.AttentionFwdTriton2.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.AttentionFwdTriton2
open Whole001 Source Whole Machine
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid, with fresh registers. -/
def launch (kernel : ComputeKernel) (p : Parameters) : KernelLaunch :=
  ⟨kernel, (programs (grid p)).map fun pid =>
    { clearRegisters := Bool.true, pids := ids pid, numPids := some (dimensions (grid p)) }⟩

/-- The windows of the existing IO do not depend on its dot engine. -/
private def anyDot : Dot Ext := ⟨fun _ _ _ _ _ _ _ _ _ _ _ _ => defaultValue _⟩

namespace IO.FP
/-- The complete Q, K, V, scale and output arrays of the source call. -/
def io (p : Parameters) : ProgramIO Ext Ext :=
  windows (Interface.io Exact.back anyDot p id (fun _ => id) [])

/-- The existing launch conditions: some bases with the source domain, and an output
region distinct from every input region. -/
def admissible (p : Parameters) (_vals : (io p).Inputs) : Prop :=
  (∃ bases, Domain p bases) ∧ (p.Out≠p.Q ∧ p.Out≠p.K ∧ p.Out≠p.V ∧ p.Out≠p.QS ∧ p.Out≠p.KS)
end IO.FP

section
variable (p : Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [launch (Source.kernel p) p]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate is the existing shifted source. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [launch (Pair.kernel p) p]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.AttentionFwdTriton2.RoundedFP
