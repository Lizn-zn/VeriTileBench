import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.triton_attention.Proofs.Pair

/-! Public rounded-real FP equivalence for the complete attention forward, backward
preprocess and backward pipeline and its shifted preprocess candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.TritonAttentionScalarABI.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open Source
open VeriTile.Bench.Repairs.TritonAttention.Whole001
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- One launch of a stage's whole grid; the earlier statement admits every permutation
of the grid as the stage's work order. -/
def stage (k : ComputeKernel) (c : Shape) (kind : Native.Kind) : KernelLaunch :=
  ⟨k, (Grid.programs (Native.gridFor c kind)).map fun pid =>
    { clearRegisters := Bool.true, pids := Grid.ids pid,
      numPids := some (fun ax => if ax=0 then (Native.gridFor c kind).1 else
        if ax=1 then (Native.gridFor c kind).2 else 1) }⟩

namespace IO.FP
/-- Q, K, V, DO and the in-place DQ in; Out, DQ, DK and DV out; L, M, NewDO and Delta as
scratch (the earlier IO's windows). -/
def io (c : Shape) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := PublicIO.inputs c
      outputs := PublicIO.outputs c
      scratch := PublicIO.scratch c
      buffers := ["Q","K","V","DO","Out","DQ","DK","DV","L","M","NewDO","Delta"]
      read := fun port _ => PublicIO.inputOffset c port
      inputMask := fun _ _ _ => True
      write := fun port _ => PublicIO.outputOffset c port
      outputMask := fun _ _ _ => True
      scratchWrite := fun port _ => PublicIO.scratchOffset c port
      scratchMask := fun _ _ _ => True }

/-- The earlier initialized-DQ domain: DQ starts at zero. -/
def admissible (c : Shape) (xs : (io c).Inputs) : Prop :=
  PublicIO.ZeroDQ (.fin 0) c xs
end IO.FP

section
variable (c : Shape) (scale : ℝ)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [stage (Native.kernelFor c scale .forward) c .forward,
    stage (Native.kernelFor c scale .preprocess) c .preprocess,
    stage (Native.kernelFor c scale .backward) c .backward]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

/-- The candidate computes the fixed-128 preprocess row base exactly by a shift. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [stage (forwardKernel c scale) c .forward,
    stage (CandidateSource.preprocessKernel c) c .preprocess,
    stage (backwardKernel c scale) c .backward]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c scale ≡[R] candidate c scale

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c scale R

end

end
end VeriTile.Bench.Repairs.TritonAttentionScalarABI.RoundedFP
