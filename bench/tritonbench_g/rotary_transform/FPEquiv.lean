import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.rotary_transform.Proofs.ProgramPair

/-! Public rounded-real FP equivalence for the complete rotary-embedding grid and its
index-shared candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.RotaryTransformTileChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.RotaryTransform
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete three-dimensional grid; an empty shape launches
nothing. -/
def launches (k : ComputeKernel) (c : Config) : List KernelLaunch :=
  if c.shape.total = 0 ∨ c.shape.half = 0 then [] else
    [⟨k, (programs c).map fun pid =>
      { pids := fun ax => if ax = 0 then pid.1 else if ax = 1 then pid.2.1 else pid.2.2,
        numPids := some fun ax => if ax = 0 then c.shape.rowBlocks else
          if ax = 1 then c.shape.batches else c.shape.heads }⟩]

namespace IO.FP
/-- The data, cosine, sine and metadata inputs, the preallocated output suffix, and every
lane of each sequence's output rows, including the pass-through tail (the earlier
native IO's result window). -/
def io (c : Config) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := PublicIO.inputs c
      outputs := PublicIO.outputs c
      scratch := []
      buffers := ["x","cos","sin","cu","offsets",TypedExecution.outputRegion c.shape]
      read := fun port _ => match port with
        | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ | ⟨5,_⟩ => fun lane => lane.1.val
        | ⟨n+6,h⟩ => False.elim (by simp [PublicIO.inputs] at h)
      inputMask := fun port _ => match port with
        | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => fun _ => True
        | ⟨3,_⟩ => fun _ => c.shape.varlen = Bool.true
        | ⟨4,_⟩ => fun _ => c.shape.offsetTensor = Bool.true
        | ⟨5,_⟩ => fun lane => 2*c.shape.half ≤ lane.1.val%c.shape.width
        | ⟨n+6,h⟩ => False.elim (by simp [PublicIO.inputs] at h)
      write := fun port _ => match port with
        | ⟨0,_⟩ => fun lane => c.shape.address (c.start lane.1.val+lane.2.1.val)
          lane.2.2.1.val lane.2.2.2.1.val
        | ⟨n+1,h⟩ => False.elim (by simp [PublicIO.outputs] at h)
      outputMask := fun port _ => match port with
        | ⟨0,_⟩ => fun lane => lane.2.1.val<c.length lane.1.val
        | ⟨n+1,h⟩ => False.elim (by simp [PublicIO.outputs] at h)
      scratchWrite := fun k => k.elim0
      scratchMask := fun k => k.elim0 }

/-- The existing conditions: a valid configuration, metadata that match it, and an output
suffix that already holds the input's pass-through tail. -/
def admissible (c : Config) (xs : (io c).Inputs) : Prop :=
  c.Valid ∧ PublicIO.domain c xs
end IO.FP

section
variable (c : Config) (cu64 off64 : Bool)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => launches (TypedExecution.kernel c.shape cu64 off64) c
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

/-- The candidate shares a repeated index computation. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => launches (IndexCSE.candidate c.shape cu64 off64) c
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c cu64 off64 ≡[R] candidate c cu64 off64

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c cu64 off64 R

end

end
end VeriTile.Bench.Repairs.RotaryTransformTileChecked.RoundedFP
