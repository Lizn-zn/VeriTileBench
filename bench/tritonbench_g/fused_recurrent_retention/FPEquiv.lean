import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.fused_recurrent_retention.Proofs.Pair

/-! Public rounded-real FP equivalence for the complete forward or backward fused recurrent
retention grid and its compare-right candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FusedRecurrentRetention.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Quoted
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- One launch of the complete three-axis grid with the runtime scale. -/
def launches (k : ComputeKernel) (s : Shape) (scale : Ext) : List KernelLaunch :=
  [⟨k, (gridPrograms s).map fun pid =>
    { arguments := [⟨"scale",.real,[],fun _ => scale⟩], clearRegisters := Bool.true,
      pids := fun ax => if ax=0 then pid.iv else if ax=1 then pid.ik else pid.head }⟩]

namespace IO.FP
/-- q, k, v, the incoming gradient, the initial state and the final-state gradient in (each
only where the mode and flags use it); the forward output and final state, or the
backward dq/dk/dv partials, out (the earlier IO's windows). -/
def io (mode : Mode) (s : Shape) (incoming finalGradient : Fin 4 → Nat) (seed final : Bool) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := PublicData.inputPorts s
      outputs := PublicData.outputPorts s
      scratch := []
      buffers := ["q","k","v","do","initial_state","d_final_state","o","dq","dk","dv","final_state"]
      read := fun i _ => PublicData.inputWindow s incoming finalGradient i
      inputMask := fun i _ _ => PublicData.inputActive mode seed final i
      write := fun i _ => PublicData.outputWindow s i
      outputMask := fun i _ _ => PublicData.outputActive mode final i
      scratchWrite := fun i => Fin.elim0 i
      scratchMask := fun i => Fin.elim0 i }

/-- The earlier admitted shape. -/
def admissible (mode : Mode) (s : Shape) (incoming finalGradient : Fin 4 → Nat) (seed final : Bool) (_xs : (io mode s incoming finalGradient seed final).Inputs) : Prop :=
  s.Admitted
end IO.FP

section
variable (mode : Mode) (s : Shape) (incoming finalGradient : Fin 4 → Nat) (seed final : Bool)
  (scale : Ext)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io mode s incoming finalGradient seed final) (IO.FP.admissible mode s incoming finalGradient seed final) where
  launches := fun _ => launches (Quoted.kernel mode s (KernelInterface.buffers s incoming finalGradient) seed final) s scale
  outputPrecision := ((IO.FP.io mode s incoming finalGradient seed final).outputs.map (·.dtype))

/-- The candidate writes the key-mask comparison with its operands swapped. -/
def candidate : RoundedKernelPair.Program (IO.FP.io mode s incoming finalGradient seed final) (IO.FP.admissible mode s incoming finalGradient seed final) where
  launches := fun _ => launches (Pair.kernel Bool.true mode (KernelInterface.layout s incoming finalGradient) seed final) s scale
  outputPrecision := ((IO.FP.io mode s incoming finalGradient seed final).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original mode s incoming finalGradient seed final scale ≡[R] candidate mode s incoming finalGradient seed final scale

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem mode s incoming finalGradient seed final scale R

end

end
end VeriTile.Bench.Repairs.FusedRecurrentRetention.RoundedFP
