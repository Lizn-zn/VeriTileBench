import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.batched_vecmat_mult.IO

/-! Public rounded-real FP equivalence for the batched vector-matrix product and
its block-first candidate over the complete two-dimensional grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.BatchedVecmatMult
open VeriTile.Bench.TritonBenchG.BatchedVecmatMult
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete `gridM × gridN` grid, with fresh registers. -/
def launch (kernel : ComputeKernel) (p : Parameters) : KernelLaunch :=
  ⟨kernel, (List.range (SourceGraph.gridCount p)).map fun pid =>
    { clearRegisters := Bool.true
      pids := fun ax => if ax=0 then pid % SourceGraph.gridM p
        else if ax=1 then pid / SourceGraph.gridM p else 0
      numPids := some (fun ax => if ax=0 then SourceGraph.gridM p
        else if ax=1 then SourceGraph.gridN p else 1) }⟩

namespace IO.FP
/-- The complete input vectors and matrices and the output of the source call. -/
def io (p : Parameters) : ProgramIO Ext Ext :=
  ofMemory (VecmatIO.memoryIO Ext p)

/-- The existing launch condition: separated input regions. -/
def admissible (p : Parameters) (_vals : (io p).Inputs) : Prop :=
  SourceGraph.InputsSeparate p
end IO.FP

section
variable (p : Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [launch (VeriTile.Bench.Repairs.BatchedVecmatMult.source p) p]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate adds the block product first. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => [launch (VeriTile.Bench.Repairs.BatchedVecmatMult.blockFirst p) p]
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP
