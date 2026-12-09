import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.attention_score.Proofs.SourcePair
import bench.tritonbench_g.attention_score.IO

/-! Public rounded-real FP equivalence for the complete attention-score grid and its
scalar-left scaling candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.AttentionScoreTileChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.AttentionScoreTileChecked.Reused
open VeriTile.Bench.Repairs.AttentionScoreTileChecked.Reused.Geometry
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid, with the existing program ids; an empty
dispatch launches nothing. -/
def launches (kernel : ComputeKernel) (c : Shape) : List KernelLaunch :=
  if RealInterface.empty c then [] else
    [.ofAlgorithm kernel ((WholeGrid.jobs c).map (RealInterface.launch c))]

namespace IO.FP
/-- The flat FP32 query, key, normalizer and output arrays of the existing Algorithm IO
(its windows do not depend on the program ids). -/
def io (c : Shape) (offset size : Int) (scale : ℝ) (window complement : Bool) : ProgramIO Ext Ext :=
  ofAlgorithmAt (RealInterface.programIO c offset size scale window complement).toAlgorithmMemoryIO
    (fun _ => 0) (fun _ => .fp32) (fun _ => .fp32)

/-- No condition on the inputs. -/
def admissible (c : Shape) (offset size : Int) (scale : ℝ) (window complement : Bool) (_xs : (io c offset size scale window complement).Inputs) : Prop :=
  True
end IO.FP

section
variable (c : Shape) (offset size : Int) (scale : ℝ) (window complement : Bool)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c offset size scale window complement) (IO.FP.admissible c offset size scale window complement) where
  launches := fun _ => launches (kernel c offset size scale window complement) c
  outputPrecision := ((IO.FP.io c offset size scale window complement).outputs.map (·.dtype))

/-- The candidate writes the FP32 score scaling as `qk_scale * qk`. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c offset size scale window complement) (IO.FP.admissible c offset size scale window complement) where
  launches := fun _ => launches (scalarLeftKernel c offset size scale window complement) c
  outputPrecision := ((IO.FP.io c offset size scale window complement).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c offset size scale window complement ≡[R] candidate c offset size scale window complement

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c offset size scale window complement R

end

end
end VeriTile.Bench.Repairs.AttentionScoreTileChecked.RoundedFP
