import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.rmsnorm_triton.IO
import bench.tritonbench_g.rmsnorm_triton.Proofs.KernelRewrite

/-! Public rounded-real FP equivalence for the complete RMSNorm row grid and its
index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RmsnormTriton.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.RmsnormTriton
open VeriTile.Bench.TritonBenchG.RmsnormTriton.Whole
open VeriTile.Bench.Repairs.RmsnormTriton.KernelGrid
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every `(batch, row)` program of the complete grid. -/
def launch (k : ComputeKernel) (g : Geometry) : KernelLaunch :=
  ⟨k, (programGrid g.parameters).map fun bm => { pids := (RmsIO.launch bm.1 bm.2).pids }⟩

/-- The source kernel with the geometry's strides, width and `eps`. -/
def source (candidate : Bool) (g : Geometry) (B : Nat) : ComputeKernel :=
  (if candidate then indexCommutedKernel else kernel) "x" "weights" "out"
    (g.input.stride 0) (g.input.stride 1) (g.input.stride 2) (g.weights.stride 0)
    (g.output.stride 0) (g.output.stride 1) (g.output.stride 2) g.width B g.eps

namespace IO.FP
/-- Every strided FP32 input row, the weight vector and every strided output row of the
existing whole-grid IO (its windows do not depend on the program ids). -/
def io (g : Geometry) : ProgramIO Ext Ext :=
  ofAlgorithmAt (ukernelWindows (RmsIO.io g)) (fun _ => 0) (fun _ => .fp32) (fun _ => .fp32)

/-- No condition on the inputs. -/
def admissible (g : Geometry) (_xs : (io g).Inputs) : Prop :=
  True
end IO.FP

section
variable (g : Geometry) (B : Nat)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io g) (IO.FP.admissible g) where
  launches := fun _ => [launch (source Bool.false g B) g]
  outputPrecision := ((IO.FP.io g).outputs.map (·.dtype))

/-- The candidate commutes a natural row-address product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io g) (IO.FP.admissible g) where
  launches := fun _ => [launch (source Bool.true g B) g]
  outputPrecision := ((IO.FP.io g).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original g B ≡[R] candidate g B

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem g B R

end

end
end VeriTile.Bench.Repairs.RmsnormTriton.RoundedFP
