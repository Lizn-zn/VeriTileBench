import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.dequantize_matmul.Proofs.Support.PairIO

/-! Public rounded-real FP equivalence for the int8 weight dequantization kernel and
its index-commuted candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.DequantizeMatmul.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelSource
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid. -/
def jobs (p : Parameters) : List (Invocation Ext) :=
  (KernelGrid.order p).map (PublicIO.invocation Exact.back p Bool.false)

namespace IO.FP
/-- The signed int8 weights and FP32 scales, and the dequantized weight matrix. -/
def io (p : Parameters) : ProgramIO Ext Ext :=
  windows (PublicIO.sourceIO Exact.back p Bool.false)

/-- The existing block, separation and signed-byte input conditions. -/
def admissible (p : Parameters) (xs : (io p).Inputs) : Prop :=
  0 < p.BK ∧ 0 < p.BN ∧ KernelGrid.Separate p ∧ PublicIO.SignedBytes xs
end IO.FP

section
variable (p : Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofJobs (kernel Bool.false p) (jobs p)]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate commutes the integer N-mask product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [.ofJobs (kernel Bool.true p) (jobs p)]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.DequantizeMatmul.RoundedFP
