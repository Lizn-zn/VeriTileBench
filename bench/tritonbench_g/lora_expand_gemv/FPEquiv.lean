import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.lora_expand_gemv.Proofs.Pair

/-! Public rounded-real FP equivalence for the LoRA expand GEMV kernel and its
unit-split candidate over the complete output-column × batch grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open FPValue
open LoraIO
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete output-column × batch grid, with fresh registers. -/
def launch (kernel : ComputeKernel) (g : Geometry) : KernelLaunch :=
  ⟨kernel, (List.range g.count).map fun q =>
    { clearRegisters := Bool.true
      pids := fun ax => if ax = 0 then q % g.N else if ax = 1 then q / g.N else 0
      numPids := some fun ax => if ax = 0 then g.N else if ax = 1 then g.B else 1 }⟩

/-- The adapter indices, activations, FP16 weights and previous output at their
source offsets, and the output. -/
def memoryIO (g : Geometry) : ProgramIO Ext Ext where
  inputs := inputs g
  outputs := outputs g
  scratch := []
  buffers := ["I", "X", "W", "Y"]
  read := Fin.cases (fun _ j => j.1.val) (Fin.cases
    (fun _ j => xoff g j.1.val j.2.1.val) (Fin.cases
    (fun _ j => woff g j.1.val j.2.1.val j.2.2.1.val)
    (Fin.cases (fun _ j => yoff g j.1.val j.2.1.val) (fun i => Fin.elim0 i))))
  inputMask := fun _ _ _ => True
  write := Fin.cases (fun _ j => yoff g j.1.val j.2.1.val) (fun i => Fin.elim0 i)
  outputMask := fun _ _ _ => True
  scratchWrite := fun i => Fin.elim0 i
  scratchMask := fun i => Fin.elim0 i
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

namespace IO.FP
/-- The adapter indices, activations, FP16 weights and previous output, and the
output rows. -/
def io (g : Geometry) : ProgramIO Ext Ext :=
  memoryIO g

/-- The existing geometry and index conditions, for the raw index table whose
selected entries are the adapter indices. -/
def admissible (g : Geometry) (xs : (io g).Inputs) : Prop :=
  ∃ raw, Valid g raw ∧ ∀ (b : Nat) (hb : b < g.B),
    xs ⟨0, by simp [io, memoryIO, inputs]⟩ (⟨b, hb⟩, PUnit.unit) = logicalIndex g raw b
end IO.FP

section
variable (g : Geometry)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io g) (IO.FP.admissible g) where
  launches := fun _ => [launch (source .singleHalf .single g.parameters) g]
  outputPrecision := ((IO.FP.io g).outputs.map (·.dtype))

/-- The candidate splits the unit-stride case. -/
def candidate : RoundedKernelPair.Program (IO.FP.io g) (IO.FP.admissible g) where
  launches := fun _ => [launch (unitSplitSource g.parameters) g]
  outputPrecision := ((IO.FP.io g).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original g ≡[R] candidate g

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem g R

end

end
end VeriTile.Bench.Repairs.LoraExpandGemv.ByteSeparated.RoundedFP
