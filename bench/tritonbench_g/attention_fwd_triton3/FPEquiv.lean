import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.attention_fwd_triton3.Proofs.CSEIO

/-! Public rounded-real FP equivalence for the streaming attention forward kernel
and its key-mask CSE candidate over the complete grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast
open VeriTile.Bench.Repairs.AttentionFwdTriton3
open VeriTile.Bench.TritonBenchG.AttentionFwdTriton3
open Host Ownership
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- One channel per input port: every active point of the complete grid. -/
def inputChannel (c : Call) (k : Fin 6) : IOChannel :=
  ⟨.real, [RealInterface.inputArity c k], RealInterface.inputRegion k⟩

/-- One channel per output port: every point of the complete grid. -/
def outputChannel (c : Call) (k : Fin 3) : IOChannel :=
  ⟨.real, [RealInterface.outputArity c k], RealInterface.outputRegion k⟩

/-- Every program of the complete grid, with fresh registers. -/
def launch (kernel : ComputeKernel) (c : Call) : KernelLaunch :=
  ⟨kernel, (Reference.Composition.allPrograms c.grid).map fun idx =>
    { clearRegisters := Bool.true, pids := idx.toPids, numPids := some c.grid.toNumPids }⟩

namespace IO.FP
/-- The six input ports and three output ports of the source call, each
flattened over the complete grid with the existing windows and masks. -/
def io (c : Call) : ProgramIO Ext Ext :=
  { inputs := [inputChannel c 0, inputChannel c 1, inputChannel c 2, inputChannel c 3,
      inputChannel c 4, inputChannel c 5]
    outputs := [outputChannel c 0, outputChannel c 1, outputChannel c 2]
    scratch := []
    buffers := ["Q","K","V","M","L","O"]
    read := fun i _ => match i with
    | ⟨0,_⟩ => fun j => RealInterface.inputAddress c 0 ((RealInterface.inputCoordinates c 0).symm j.1)
    | ⟨1,_⟩ => fun j => RealInterface.inputAddress c 1 ((RealInterface.inputCoordinates c 1).symm j.1)
    | ⟨2,_⟩ => fun j => RealInterface.inputAddress c 2 ((RealInterface.inputCoordinates c 2).symm j.1)
    | ⟨3,_⟩ => fun j => RealInterface.inputAddress c 3 ((RealInterface.inputCoordinates c 3).symm j.1)
    | ⟨4,_⟩ => fun j => RealInterface.inputAddress c 4 ((RealInterface.inputCoordinates c 4).symm j.1)
    | ⟨5,_⟩ => fun j => RealInterface.inputAddress c 5 ((RealInterface.inputCoordinates c 5).symm j.1)
    inputMask := fun i _ => match i with
    | ⟨0,_⟩ => fun j => RealInterface.inputActive c 0 ((RealInterface.inputCoordinates c 0).symm j.1)
    | ⟨1,_⟩ => fun j => RealInterface.inputActive c 1 ((RealInterface.inputCoordinates c 1).symm j.1)
    | ⟨2,_⟩ => fun j => RealInterface.inputActive c 2 ((RealInterface.inputCoordinates c 2).symm j.1)
    | ⟨3,_⟩ => fun j => RealInterface.inputActive c 3 ((RealInterface.inputCoordinates c 3).symm j.1)
    | ⟨4,_⟩ => fun j => RealInterface.inputActive c 4 ((RealInterface.inputCoordinates c 4).symm j.1)
    | ⟨5,_⟩ => fun j => RealInterface.inputActive c 5 ((RealInterface.inputCoordinates c 5).symm j.1)
    write := fun o _ => match o with
    | ⟨0,_⟩ => fun j => RealInterface.outputAddress c 0 ((RealInterface.outputCoordinates c 0).symm j.1)
    | ⟨1,_⟩ => fun j => RealInterface.outputAddress c 1 ((RealInterface.outputCoordinates c 1).symm j.1)
    | ⟨2,_⟩ => fun j => RealInterface.outputAddress c 2 ((RealInterface.outputCoordinates c 2).symm j.1)
    outputMask := fun o _ => match o with
    | ⟨0,_⟩ => fun _ => RealInterface.outputActive c 0
    | ⟨1,_⟩ => fun _ => RealInterface.outputActive c 1
    | ⟨2,_⟩ => fun _ => RealInterface.outputActive c 2
    scratchWrite := fun k => Fin.elim0 k
    scratchMask := fun k => Fin.elim0 k
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- The existing launch condition: a positive key block. -/
def admissible (c : Call) (_vals : (io c).Inputs) : Prop :=
  0 < c.BN
end IO.FP

section
variable (c : Call)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [launch (Kernels.source (ScaleBinding.template c)) c]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

/-- The candidate computes the key mask once per block. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [launch (Kernels.keyMaskCSE (ScaleBinding.template c)) c]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c ≡[R] candidate c

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c R

end

end
end VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP
