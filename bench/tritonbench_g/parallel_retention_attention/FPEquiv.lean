import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.parallel_retention_attention.Proofs.Support.PairIO

/-! Public rounded-real FP equivalence for one program of the parallel retention
forward and backward kernels and their fused candidates.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ParallelRetentionAttention.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Kernel
open Kernel.Native
open PublicIO
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The forward program's query, key and value windows and its output tile. -/
def forwardWindows (s : Shape) (tile : Tile) : ProgramIO Ext Ext where
  inputs := forwardInputs s
  outputs := forwardOutputs s
  scratch := []
  buffers := ["q", "k", "v", "o"]
  read := forwardRead s
  inputMask := fun _ _ _ => True
  write := Fin.cases (fun _ j => forwardAddress s tile j) (fun k => k.elim0)
  outputMask := Fin.cases (fun _ j => activeTile s.T s.DV (tile.chunk * 128) (tile.value * s.BV) j)
    (fun k => k.elim0)
  scratchWrite := fun k => k.elim0
  scratchMask := fun k => k.elim0
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The backward program's input windows and its `dq`, `dk` and `dv` shards. -/
def backwardWindows (s : Shape) (tile : Tile) : ProgramIO Ext Ext where
  inputs := backwardInputs s
  outputs := backwardOutputs s
  scratch := []
  buffers := ["q", "k", "v", "g", "dq", "dk", "dv"]
  read := backwardRead s
  inputMask := fun _ _ _ => True
  write := backwardWrite s tile
  outputMask := backwardMask s tile
  scratchWrite := fun k => k.elim0
  scratchMask := fun k => k.elim0
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

namespace IO.FP
/-- The windows of the selected program. -/
def io (s : Shape) (tile : Tile) (backward : Bool) : ProgramIO Ext Ext :=
  if backward then backwardWindows s tile else forwardWindows s tile

/-- The existing shape contract and program domain (block 128 forward, 64 backward). -/
def admissible (s : Shape) (tile : Tile) (backward : Bool) (_xs : (io s tile backward).Inputs) : Prop :=
  ShapeContract s ∧ ProgramDomain s (if backward then 64 else 128) tile
end IO.FP

section
variable (s : Shape) (tile : Tile)

/-- The forward source at the program of `tile`. -/
def originalForward : RoundedKernelPair.Program (IO.FP.io s tile Bool.false) (IO.FP.admissible s tile Bool.false) where
  launches := fun _ => KernelLaunch.each [PublicIO.forwardInvocation Ext s tile]
  outputPrecision := ((IO.FP.io s tile Bool.false).outputs.map (·.dtype))

/-- The forward candidate fuses two assignments. -/
def candidateForward : RoundedKernelPair.Program (IO.FP.io s tile Bool.false) (IO.FP.admissible s tile Bool.false) where
  launches := fun _ => KernelLaunch.each [Fused.forwardInvocation (α := Ext) s tile]
  outputPrecision := ((IO.FP.io s tile Bool.false).outputs.map (·.dtype))

/-- The backward source at the program of `tile`. -/
def originalBackward : RoundedKernelPair.Program (IO.FP.io s tile Bool.true) (IO.FP.admissible s tile Bool.true) where
  launches := fun _ => KernelLaunch.each [PublicIO.backwardInvocation Ext s tile]
  outputPrecision := ((IO.FP.io s tile Bool.true).outputs.map (·.dtype))

/-- The backward candidate fuses the paired assignments. -/
def candidateBackward : RoundedKernelPair.Program (IO.FP.io s tile Bool.true) (IO.FP.admissible s tile Bool.true) where
  launches := fun _ => KernelLaunch.each [Fused.backwardInvocation (α := Ext) s tile]
  outputPrecision := ((IO.FP.io s tile Bool.true).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemForward (R : Rules) : Prop :=
  originalForward s tile ≡[R] candidateForward s tile

abbrev inequivalenceProblemForward (R : Rules) : Prop := ¬ equivalenceProblemForward s tile R

def equivalenceProblemBackward (R : Rules) : Prop :=
  originalBackward s tile ≡[R] candidateBackward s tile

abbrev inequivalenceProblemBackward (R : Rules) : Prop := ¬ equivalenceProblemBackward s tile R

end

end
end VeriTile.Bench.Repairs.ParallelRetentionAttention.RoundedFP
