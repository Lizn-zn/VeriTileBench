import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.decay_cumsum.Proofs.SourcePair
import bench.tritonbench_g.decay_cumsum.IO

/-! Public rounded-real FP equivalence for one program of a decay-cumsum stage and
its mask-index candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.DecayCumsum.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The inputs and outputs of the selected stage and phase, for program `prog`. -/
def io (kind : DecayCumsum.Kind) (h : Call) (p : Phase) (prog : Geometry.Program h p) (scale : ℝ) : ProgramIO Ext Ext :=
  windows (DecayIO.io Exact.back kind h p prog scale)

/-- The phase is one of the call's main or tail phases. -/
def admissible (kind : DecayCumsum.Kind) (h : Call) (p : Phase) (prog : Geometry.Program h p) (scale : ℝ) (_xs : (io kind h p prog scale).Inputs) : Prop :=
  p ∈ phases h
end IO.FP

section
variable (kind : DecayCumsum.Kind) (h : Call) (p : Phase) (prog : Geometry.Program h p) (scale : ℝ)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io kind h p prog scale) (IO.FP.admissible kind h p prog scale) where
  launches := fun _ => [.ofJobs (Kernels.source kind h p scale) [DecayIO.launch Exact.back kind h p prog scale]]
  outputPrecision := ((IO.FP.io kind h p prog scale).outputs.map (·.dtype))

/-- The candidate commutes the signed mask-index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io kind h p prog scale) (IO.FP.admissible kind h p prog scale) where
  launches := fun _ => [.ofJobs (Kernels.indexCommuted kind h p scale) [DecayIO.launch Exact.back kind h p prog scale]]
  outputPrecision := ((IO.FP.io kind h p prog scale).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original kind h p prog scale ≡[R] candidate kind h p prog scale

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem kind h p prog scale R

end

end
end VeriTile.Bench.Repairs.DecayCumsum.RoundedFP
