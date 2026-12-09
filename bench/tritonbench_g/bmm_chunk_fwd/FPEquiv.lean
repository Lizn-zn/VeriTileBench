import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.NativeInterface

/-! Public rounded-real FP equivalence for the complete chunked-BMM forward schedule
(main grid and causal cleanup) and its index-commuted candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open VeriTile.Bench.Repairs.BmmChunkFwd.KernelInterface
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The main grid of `kernel`, with the existing program ids and fresh registers. -/
def main (kernel : ComputeKernel) (p : Parameters) (c : Host.Config) : KernelLaunch :=
  ⟨kernel, (FPGrid.allPrograms (parameters p) c).map fun pid =>
    { clearRegisters := Bool.true, pids := pid.toPids,
      numPids := some ((parameters p).grid c).toNumPids }⟩

/-- The causal cleanup grid that clears the upper triangle. -/
def cleanup (p : Parameters) : KernelLaunch :=
  ⟨Kernels.clearUpperKernel p.Out p.shape.chunk (p.shape.chunks*p.shape.groups),
    (Finset.univ.toList : List (Cleanup.PID (parameters p))).map fun pid =>
      { clearRegisters := Bool.true, pids := pid.toPids,
        numPids := some ((parameters p).grid Cleanup.config).toNumPids }⟩

/-- The existing host order: nothing for an empty output, else the main grid and
then, for causal calls, the cleanup grid. -/
def launches (kernel : ComputeKernel) (p : Parameters) (c : Host.Config) : List KernelLaunch :=
  if p.shape.outputSize = 0 then [] else
    main kernel p c :: if p.causal then [cleanup p] else []

namespace IO.FP
/-- The A, B, signed sequence-id and initial FP32 output arrays and the FP32 output, with
the existing read and write masks (as in the earlier native IO). -/
def io (p : Parameters) (c : Host.Config) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := BmmIO.Native.inputs p
      outputs := BmmIO.Native.outputs p
      scratch := []
      buffers := [p.A,p.B,Region.cast p.Seq,p.Out]
      read
        | ⟨0,_⟩,_,i | ⟨1,_⟩,_,i | ⟨2,_⟩,_,i | ⟨3,_⟩,_,i => i.1.val
      inputMask
        | ⟨0,_⟩,_,i => BmmIO.Native.readMask p c 0 i.1.val
        | ⟨1,_⟩,_,i => BmmIO.Native.readMask p c 1 i.1.val
        | ⟨2,_⟩,_,i => BmmIO.Native.readMask p c 2 i.1.val
        | ⟨3,_⟩,_,_ => True
      write | ⟨0,_⟩,_,i => i.1.val
      outputMask | ⟨0,_⟩,_,i => BmmIO.Native.writeMask p c i.1.val
      scratchWrite := fun k => Fin.elim0 k
      scratchMask := fun k => Fin.elim0 k }

/-- No condition on the inputs. -/
def admissible (p : Parameters) (c : Host.Config) (_xs : (io p c).Inputs) : Prop :=
  True
end IO.FP

section
variable (p : Parameters) (c : Host.Config)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p c) (IO.FP.admissible p c) where
  launches := fun _ => launches (Kernels.fp32Source (parameters p) c) p c
  outputPrecision := ((IO.FP.io p c).outputs.map (·.dtype))

/-- The candidate commutes an integer head-index product. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p c) (IO.FP.admissible p c) where
  launches := fun _ => launches (Kernels.indexCommutedKernel (parameters p) c) p c
  outputPrecision := ((IO.FP.io p c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original p c ≡[R] candidate p c

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem p c R

end

end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
