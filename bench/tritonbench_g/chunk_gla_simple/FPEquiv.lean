import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.chunk_gla_simple.Proofs.Pair

/-! Public rounded-real FP equivalence for the complete simple-GLA output grid and its
row-reused candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.PublicIO
open Host
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid, with the existing program ids. -/
def launch (k : ComputeKernel) (c : Shape) : KernelLaunch :=
  ⟨k, (FPGrid.programs c).map fun q => { pids := q.toPids, numPids := some (grid c).toNumPids }⟩

namespace IO.FP
/-- The flat q, k, v, h and g inputs and the FP32 output (as in the earlier native IO). -/
def io (c : Shape) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := PublicIO.nativeInputs c
      outputs := [⟨.fp32, [c.heads, c.T, c.V], "o"⟩]
      scratch := []
      buffers := ["q","k","v","h","g","o"]
      read := fun port _ => match port with
        | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ => fun j => j.1.val
      inputMask := fun _ _ _ => True
      write := Fin.cases (fun _ j => j.1.val*(c.T*c.V)+j.2.1.val*c.V+j.2.2.1.val)
        (fun o => o.elim0)
      outputMask := fun _ _ _ => True
      scratchWrite := fun o => o.elim0
      scratchMask := fun o => o.elim0 }

/-- The existing launch condition: a positive time block. -/
def admissible (c : Shape) (_xs : (io c).Inputs) : Prop :=
  0 < c.BT
end IO.FP

section
variable (c : Shape) (scale : ℝ)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [launch (kernel c scale) c]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

/-- The candidate reuses the generated lane vector for row addresses. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [launch (rowReusedKernel c scale) c]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c scale ≡[R] candidate c scale

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c scale R

end

end
end VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP
