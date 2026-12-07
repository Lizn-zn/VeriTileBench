import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.PairIO

/-! Public rounded-real FP equivalence for the chunked backward dq/dk/dg kernel and
its tail-bound candidate over the complete key × time × head grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Whole
open KernelNativeCarrier
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the complete grid, with fresh registers. -/
def launch (kernel : ComputeKernel) (c : Config) : KernelLaunch :=
  ⟨kernel, (allCTAs c).map fun a =>
    { clearRegisters := Bool.true
      pids := fun i => if i = 0 then a.key.val else if i = 1 then a.time.val
        else if i = 2 then a.head.val else 0
      numPids := some fun i => if i = 0 then c.NK else if i = 1 then c.NT
        else if i = 2 then c.heads else 1 }⟩

namespace IO.FP
/-- The seven flat inputs `q`, `k`, `v`, `h`, `g`, `do`, `dh` and the three flat
outputs `dq`, `dk`, `dg`. -/
def io (c : Config) : ProgramIO Ext Ext :=
  flat (IO.nativeInputs c) (IO.nativeOutputs c) regions

/-- No discrete input condition beyond the shapes. -/
def admissible (c : Config) (_xs : (io c).Inputs) : Prop :=
  True
end IO.FP

section
variable (c : Config)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [launch (Whole.kernel (nativeConfig c)) c]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

/-- The candidate reuses the chunk-end bound in the final gate mask. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [launch (PairConnection.kernel (nativeConfig c)) c]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c ≡[R] candidate c

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c R

end

end
end VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
