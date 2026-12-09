import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.context_attn_nopad.Proofs.PairEquivalence

/-! Public rounded-real FP equivalence for the no-padding context-attention kernel and its
block-start-reuse candidate over the selected grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ContextAttnNopad.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.ContextAttnNopad
open Host
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the selected grid, with the grid size installed. -/
def jobs (c : Call) (r : Regions) : List (Invocation Ext) :=
  (FPHost.jobs c).map fun idx =>
    { kernel := KernelOnly.kernel c r
      backend := Exact.back
      pids := idx.toPids
      numPids := some c.grid.toNumPids }

namespace IO.FP
/-- The live Q, K and V coordinates and the signed start and length metadata, and
the live output coordinates. -/
def io (c : Call) (r : Regions) : ProgramIO Ext Ext :=
  { inputs := IOData.inputs c r
    outputs := IOData.outputs c r
    scratch := []
    buffers := [r.query, r.key, r.value, r.start, r.sequence, r.out]
    read := fun i _ => IOData.read c r i
    inputMask := fun i _ => IOData.inputActive c r i
    write := fun i _ => match i with | ⟨0, _⟩ => IOData.address c c.o
    outputMask := fun i _ => match i with | ⟨0, _⟩ => IOData.active c
    scratchWrite := fun i => Fin.elim0 i
    scratchMask := fun i => Fin.elim0 i
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- The existing conditions: the output is separate from the metadata, and the
metadata records the call's starts and lengths. -/
def admissible (c : Call) (r : Regions) (xs : (io c r).Inputs) : Prop :=
  r.out ≠ r.start ∧ r.out ≠ r.sequence ∧ IOData.domain c r xs
end IO.FP

section
variable (c : Call) (r : Regions)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c r) (IO.FP.admissible c r) where
  launches := fun _ => [.ofInvocations (KernelOnly.kernel c r) (jobs c r)]
  outputPrecision := ((IO.FP.io c r).outputs.map (·.dtype))

/-- The candidate reuses the previously computed scalar block origin. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c r) (IO.FP.admissible c r) where
  launches := fun _ => [.ofInvocations (blockStartReusedFP32 c.layout r c.scale) (jobs c r)]
  outputPrecision := ((IO.FP.io c r).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c r ≡[R] candidate c r

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c r R

end

end
end VeriTile.Bench.Repairs.ContextAttnNopad.KernelOnly.RoundedFP
