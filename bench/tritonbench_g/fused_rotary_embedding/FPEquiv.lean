import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.fused_rotary_embedding.Proofs.Support.PairIO

/-! Public rounded-real FP equivalence for the decoding fused rotary-embedding
kernel and its shared-offset candidate over the complete source grid.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open FusedRotaryEmbedding
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- Every program of the source grid, with fresh registers. -/
def launch (kernel : ComputeKernel) (c : Config) : KernelLaunch :=
  ⟨kernel, (programs c.shape).map fun pid =>
    { clearRegisters := Bool.true
      pids := fun ax => if ax = 0 then pid.1 else if ax = 1 then pid.2 else 0
      numPids := some fun _ => 1 }⟩

namespace IO.FP
/-- Q, K, V, cosine, sine, context lengths and block tables; the in-place Q and
the indirect K and V caches. -/
def io (c : Config) : ProgramIO Ext Ext :=
  { inputs := PublicIO.inputChannels c.shape
    outputs := PublicIO.outputChannels c.shape
    scratch := []
    buffers := ["q", "k", "v", "cos", "sin", "context_lengths", "BLOCK_TABLES", "k_cache", "v_cache"]
    read := PublicIO.inputRead c.shape
    inputMask := fun _ _ _ => True
    write := PublicIO.outputWrite c
    outputMask := fun _ _ _ => True
    scratchWrite := fun k => k.elim0
    scratchMask := fun k => k.elim0
    schedule := fun _ => []
    encode := id
    observe := fun _ _ => id }

/-- The existing configuration condition and the selected metadata entries. -/
def admissible (c : Config) (xs : (io c).Inputs) : Prop :=
  c.Valid ∧ PublicIO.metadataDomain c xs
end IO.FP

section
variable (c : Config)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [launch (Source.decoding_fused_rotary_embedding_kernel (Source.parameters c.shape)) c]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

/-- The candidate shares the head-group offset. -/
def candidate : RoundedKernelPair.Program (IO.FP.io c) (IO.FP.admissible c) where
  launches := fun _ => [launch (Source.decoding_fused_rotary_embedding_kernel_sharedKernel
    (Source.parameters c.shape)) c]
  outputPrecision := ((IO.FP.io c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original c ≡[R] candidate c

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem c R

end

end
end VeriTile.Bench.Repairs.FusedRotaryEmbeddingTileChecked.RoundedFP
