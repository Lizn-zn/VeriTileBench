import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.sgmv_expand_slice.IO
import bench.tritonbench_g.sgmv_expand_slice.Proofs.IONative

/-! Public rounded-real FP equivalence for the complete SGMV expand-slice grid and its
tile-index-reuse candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The selected FP32 input, FP16 weight and FP32 output ABI; metadata widths and the
ADD_INPUTS flag stay free. -/
def abi (starts lengths adapters : MetadataWidth) (addInputs : Bool) : SourceABI :=
  ⟨.single, .half, .single, starts, lengths, adapters, addInputs⟩

/-- One launch per segment, in segment order (segments may overlap in the output);
each launch starts that segment's tile programs. -/
def launches (kernel : KernelArgs → ComputeKernel) (p : KernelArgs) (shape : Shape)
    (segments : List Segment) : List KernelLaunch :=
  (List.range segments.length).map fun b =>
    ⟨kernel {p with batch := b}, ((jobs shape.columns segments).filter (·.batch = b)).map fun j =>
      { pids := fun ax => if ax = 0 then j.pid else 0
        numPids := some fun ax => if ax = 0 then j.count else 1 }⟩

namespace IO.FP
/-- Input, FP16 weights, the entry output tensor and the three signed metadata lists; every
output cell is compared, including cells outside all segments (the earlier IO's result
window). -/
def io (p : KernelArgs) (shape : Shape) (segments : List Segment) : ProgramIO Ext Ext :=
  ofMemory
    { inputs := PublicIO.inputChannels p shape segments
      outputs := PublicIO.outputChannels p shape
      scratch := []
      buffers := [p.input,p.weight,p.output,p.starts,p.lengths,p.adapters]
      read := PublicIO.inputRead p shape segments
      inputMask := PublicIO.inputMask p shape segments
      write := PublicIO.outputWrite p shape segments
      outputMask := fun _ _ _ => True
      scratchWrite := fun k => k.elim0
      scratchMask := fun k => k.elim0 }

/-- The existing conditions: metadata of active segments match the host segments, private
output region, segments that fit, matching host and kernel dimensions, slice capacity
and a contiguous output layout. -/
def admissible (p : KernelArgs) (shape : Shape) (segments : List Segment) (xs : (io p shape segments).Inputs) : Prop :=
  PublicIO.metadataDomain p shape segments xs ∧ SourceGrid.PrivateRegions p ∧
    (∀ segment ∈ segments, SegmentFits shape segment) ∧ p.inner = shape.inner ∧
    p.columns = shape.columns ∧ p.slice = shape.slice ∧
    shape.slice + shape.columns ≤ shape.outputColumns ∧
    GridStride.Contiguous shape.outputRows shape.outputColumns p.outputRowStride p.outputColumnStride
end IO.FP

section
variable (starts lengths adapters : MetadataWidth) (addInputs : Bool) (p : KernelArgs) (shape : Shape)
  (segments : List Segment)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io p shape segments) (IO.FP.admissible p shape segments) where
  launches := fun _ => launches (kernel (abi starts lengths adapters addInputs)) p shape segments
  outputPrecision := ((IO.FP.io p shape segments).outputs.map (·.dtype))

/-- The candidate reuses the computed tile offsets instead of recomputing tile indices. -/
def candidate : RoundedKernelPair.Program (IO.FP.io p shape segments) (IO.FP.admissible p shape segments) where
  launches := fun _ => launches (ByteSeparated.IndexReuse.kernel (abi starts lengths adapters addInputs)) p shape segments
  outputPrecision := ((IO.FP.io p shape segments).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original starts lengths adapters addInputs p shape segments ≡[R] candidate starts lengths adapters addInputs p shape segments

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem starts lengths adapters addInputs p shape segments R

end

end
end VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
