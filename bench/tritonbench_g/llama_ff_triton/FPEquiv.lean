import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Array
import bench.tritonbench_g.llama_ff_triton.Proofs.Support.PairSchedule

/-! Public rounded-real FP equivalence for the complete RMSNorm-SwiGLU grid and its
index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.LlamaFFScalarCast.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Execution
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- One launch of the complete grid; every program sets its program ids. -/
def launches (k : ComputeKernel) (p : Parameters) : List KernelLaunch :=
  [⟨k, (List.range (Grid.count p)).map fun pid =>
    { pids := axis0 pid, setPids := fun _ => Bool.true }⟩]

namespace IO.FP
/-- The activations and the selected storage branch of W1, W3 and the RMS weight (FP16
views, or int8 byte views on the same buffers), each restricted to the earlier IO's
finite read footprint, and the whole FP16 output. -/
def io (p : Parameters) : ProgramIO Ext Ext :=
  ofArray Interface.inputPorts (Interface.reads p) (Interface.outputPorts p)
    ["A","W1","W3","RMS","OUT"] (fun ⟨0,_⟩ j => p.columns*j.1.val+j.2.1.val)

/-- The earlier int8 condition on every byte that is read. -/
def admissible (p : Parameters) (xs : (io p).Inputs) : Prop :=
  (∀ j, Float8E5Bits.isInt8 (ArrayIO.get Interface.inputPorts (Interface.reads p) xs (4 : Fin 7) j) = Bool.true) ∧
  (∀ j, Float8E5Bits.isInt8 (ArrayIO.get Interface.inputPorts (Interface.reads p) xs (5 : Fin 7) j) = Bool.true) ∧
  (∀ j, Float8E5Bits.isInt8 (ArrayIO.get Interface.inputPorts (Interface.reads p) xs (6 : Fin 7) j) = Bool.true)
end IO.FP

section
variable (p : Parameters)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => launches (source p) p
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

/-- The candidate commutes the signed output row-index multiplication. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p) (IO.FP.admissible p) where
  launches := fun _ => launches (PairSource.candidate p) p
  outputPrecision := ((IO.FP.io p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p ≡[R] candidate p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p R

end

end
end VeriTile.Bench.Repairs.LlamaFFScalarCast.RoundedFP
