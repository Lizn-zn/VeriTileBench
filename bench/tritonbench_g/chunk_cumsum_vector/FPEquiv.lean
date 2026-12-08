import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.chunk_cumsum_vector.Proofs.PublicNativeIO
import bench.tritonbench_g.chunk_cumsum_vector.IO

/-! Public rounded-real FP equivalence for one feature-tile program of the vector chunk
cumsum kernel and its sum-left candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Program `p` of the source kernel, with the existing program ids. -/
def launch (k : ComputeKernel) {h : Call} (p : Geometry.Program h) : KernelLaunch :=
  ⟨k, [{ pids := fun ax => if ax = 0 then p.feature else if ax = 1 then p.row else 0,
         setPids := fun ax => decide (ax < 2) }]⟩

namespace IO.FP
/-- The program's strided input and output tiles in the call's dtypes, with the tail-feature
mask (as in the earlier native IO). -/
def io (h : Call) (c : Config) (p : Geometry.Program h) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := NativeIO.inputChannels h
      outputs := NativeIO.outputChannels h
      scratch := []
      buffers := [h.input, h.output]
      read := NativeIO.inputRead h p
      inputMask := NativeIO.inputMask h p
      write := NativeIO.outputWrite h p
      outputMask := NativeIO.outputMask h p
      scratchWrite := fun k => k.elim0
      scratchMask := fun k => k.elim0 }

/-- The existing conditions: an injective output layout separate from the input, and a
listed configuration. -/
def admissible (h : Call) (c : Config) (p : Geometry.Program h) (_xs : (io h c p).Inputs) : Prop :=
  Geometry.OutputLayout h ∧ c ∈ configurations
end IO.FP

section
variable (h : Call) (c : Config) (p : Geometry.Program h)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io h c p) (IO.FP.admissible h c p) where
  launches := fun _ => [launch (Kernels.chunk_global_cumsum_vector_kernel h c) p]
  outputPrecision := ((IO.FP.io h c p).outputs.map (·.dtype))

/-- The candidate swaps the FP32 carry-add operands. -/
def candidate : RoundedKernelPair.Program (IO.FP.io h c p) (IO.FP.admissible h c p) where
  launches := fun _ => [launch (Kernels.chunk_global_cumsum_vector_kernel_sum_leftKernel h c) p]
  outputPrecision := ((IO.FP.io h c p).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original h c p ≡[R] candidate h c p

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem h c p R

end

end
end VeriTile.Bench.Repairs.ChunkCumsumVector.RoundedFP
