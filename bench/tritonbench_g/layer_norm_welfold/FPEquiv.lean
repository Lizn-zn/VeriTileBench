import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.layer_norm_welfold.Proofs.PairEquivalence

/-! Public rounded-real FP equivalence for the Welford LayerNorm forward kernel and its
row-offset-reusing candidate over the complete row grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.LayerNormWelfold.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Reuse
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every row program, with or without the reused row offset. -/
def launch (reuse : Bool) (Y Mean Rstd : RegionName) (S D : Nat) (c : Configuration) :
    KernelLaunch :=
  .ofJobs (SourceCode.selected reuse "X" "W" "Bias" Y Mean Rstd S D c.block (Readable.tree c.tree))
    ((List.range S).map (PairIO.invocation Exact.back reuse Y Mean Rstd S D c.block c.tree))

namespace IO.FP
/-- The X rows, weight and bias, and the BF16 Y rows with each row's FP32 mean and
reciprocal standard deviation. -/
def io (Y Mean Rstd : RegionName) (S D : Nat) (c : Configuration) : ProgramIO Ext Ext :=
  windows (PairIO.layerNormIO Exact.back id Bool.false Y Mean Rstd S D c.block c.tree)

/-- The existing region separation. -/
def admissible (Y Mean Rstd : RegionName) (S D : Nat) (c : Configuration) (_xs : (io Y Mean Rstd S D c).Inputs) : Prop :=
  Separation "X" "W" "Bias" Y Mean Rstd
end IO.FP

section
variable (Y Mean Rstd : RegionName) (S D : Nat) (c : Configuration)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io Y Mean Rstd S D c) (IO.FP.admissible Y Mean Rstd S D c) where
  launches := fun _ => [launch Bool.false Y Mean Rstd S D c]
  outputPrecision := ((IO.FP.io Y Mean Rstd S D c).outputs.map (·.dtype))

/-- The candidate reuses the row offset. -/
def candidate : RoundedKernelPair.Program (IO.FP.io Y Mean Rstd S D c) (IO.FP.admissible Y Mean Rstd S D c) where
  launches := fun _ => [launch Bool.true Y Mean Rstd S D c]
  outputPrecision := ((IO.FP.io Y Mean Rstd S D c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original Y Mean Rstd S D c ≡[R] candidate Y Mean Rstd S D c

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem Y Mean Rstd S D c R

end

end
end VeriTile.Bench.Repairs.LayerNormWelfold.RoundedFP
