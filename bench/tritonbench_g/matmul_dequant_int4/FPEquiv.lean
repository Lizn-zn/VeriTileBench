import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.matmul_dequant_int4.IO

/-! Public rounded-real FP equivalence for the INT4 dequantization kernel and its
unit-column-stride specialization over the complete two-axis grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.MatmulDequantInt4GridYChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.MatmulDequantInt4GridYChecked
open PublicIO
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid. -/
def jobs (f : Source.Profile) (p : Source.Parameters) : List (Invocation Ext) :=
  (List.range (KernelGrid.count p)).map (invocation f Exact.back p)

namespace IO.FP
/-- Packed signed INT32 weights and zeros, the FP16 or FP32 scales and the
dequantized output in the selected profile. -/
def io (f : Source.Profile) (p : Source.Parameters) : ProgramIO Ext Ext :=
  windows (dequantIO f Exact.back p)

/-- The existing grid condition. -/
def admissible (f : Source.Profile) (p : Source.Parameters) (_xs : (io f p).Inputs) : Prop :=
  KernelGrid.Valid p
end IO.FP

section
variable (f : Source.Profile) (p : Source.Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io f p) (IO.FP.admissible f p) where
  launches := fun _ => [.ofJobs (Source.source f p) (jobs f p)]
  outputPrecision := ((IO.FP.io f p).outputs.map (·.dtype))

/-- The candidate is specialized to unit output column stride. -/
def candidate : RoundedKernelPair.Program (IO.FP.io f p) (IO.FP.admissible f p) where
  launches := fun _ => [.ofJobs (unitSource f p) (jobs f p)]
  outputPrecision := ((IO.FP.io f p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original f p ≡[R] candidate f p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem f p R

end

end
end VeriTile.Bench.Repairs.MatmulDequantInt4GridYChecked.RoundedFP
