import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.chunk_retention_ops.Proofs.ScaleFirstPair

/-! Public rounded-real FP equivalence for one program of a selected chunked-retention
stage and its scale-first candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelPacket
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

namespace IO.FP
/-- The inputs and every output of the selected stage, for the program of `a`. -/
def io (a : Call) : ProgramIO Ext Ext :=
  windows (PublicIO.io (α := Ext) Exact.back id id a)

/-- No condition beyond the call. -/
def admissible (a : Call) (_xs : (io a).Inputs) : Prop :=
  True
end IO.FP

section
variable (a : Call)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io a) (IO.FP.admissible a) where
  launches := fun _ => [.ofJobs a.kernel [PublicIO.launch Exact.back a]]
  outputPrecision := ((IO.FP.io a).outputs.map (·.dtype))

/-- The candidate multiplies by the scale first in the forward output. -/
def candidate : RoundedKernelPair.Program (IO.FP.io a) (IO.FP.admissible a) where
  launches := fun _ => [.ofJobs (PairIO.candidateKernel a) [PublicIO.launch Exact.back a]]
  outputPrecision := ((IO.FP.io a).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original a ≡[R] candidate a

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem a R

end

end
end VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.RoundedFP
