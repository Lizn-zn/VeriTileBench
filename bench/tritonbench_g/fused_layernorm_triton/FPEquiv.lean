import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.fused_layernorm_triton.Proofs.PairEquivalence

/-! Public rounded-real FP equivalence for the fused LayerNorm forward kernel and its
hoisted candidate over the complete row grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FusedLayernormTriton.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.FusedLayernormTriton
open FPStages
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Equality is not observed by the launch layout. -/
private def anyEq : Ext → Ext → Bool := fun _ _ => Bool.false

/-- The source with or without the hoisted loads, one program per row. -/
def launch (hoist : Bool) (p : Pair.Parameters) : KernelLaunch :=
  .ofJobs (SourcePieces.source hoist p.X p.W p.Bias p.Y p.Mean p.Rstd p.rows p.D
      p.configuration.block p.configuration.tree)
    ((List.range p.rows).map (PairIO.invocation hoist Exact.back anyEq p.X p.W p.Bias p.Y p.Mean
      p.Rstd p.rows p.D p.configuration))

namespace IO.FP
/-- The X rows, weight and bias, and the Y rows with each row's mean and
reciprocal standard deviation. -/
def io (p : Pair.Parameters) : ProgramIO Ext Ext :=
  windows (PairIO.io Bool.false Exact.back anyEq id p.X p.W p.Bias p.Y p.Mean p.Rstd p.rows p.D
    p.configuration)

/-- No condition beyond the call; the call carries its positivity and
region-separation facts. -/
def admissible (p : Pair.Parameters) (_xs : (io p).Inputs) : Prop :=
  True
end IO.FP

section
variable (p : Pair.Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [launch Bool.false p]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate hoists the loads. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [launch Bool.true p]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.FusedLayernormTriton.RoundedFP
