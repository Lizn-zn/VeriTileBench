import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.tritonbench_g.chunk_gla_fwd.IO
import bench.tritonbench_g.chunk_gla_fwd.Proofs.PairInter
import bench.tritonbench_g.chunk_gla_fwd.Proofs.PairIntra
import bench.tritonbench_g.chunk_gla_fwd.Proofs.PairSplit
import bench.tritonbench_g.chunk_gla_fwd.Proofs.PairMerge
import bench.tritonbench_g.chunk_gla_fwd.Proofs.PairOutput

/-! Public rounded-real FP equivalence for the chunked gated-linear-attention forward host
pipelines, one problem per rewritten stage kernel.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ChunkGlaFwd.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.TritonBenchG.ChunkGlaFwd
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The two host pipelines: the producer (attention matrix) and the consumer (output). -/
inductive Part where
  | producer | consumer

/-- The stage whose kernel a candidate replaces. -/
inductive Swap where
  | inter | intra | split | merge | output
  deriving DecidableEq

/-- One launch of every program of a grid; programs of an ordinary grid write disjoint
cells, so they run in any order. -/
def gridLaunch (k : ComputeKernel) (g : Grid) : KernelLaunch :=
  let d := fun i => g.dims.getD i 1
  ⟨k, (List.range (d 0)).flatMap fun x => (List.range (d 1)).flatMap fun y =>
    (List.range (d 2)).map fun z =>
      { pids := fun ax => if ax=0 then x else if ax=1 then y else if ax=2 then z else 0
        numPids := some fun ax => if ax<3 then d ax else 1 }⟩

/-- The inter-block stage kernel. -/
def interKernel (c : Host.Dimensions) (scale : ℝ) (swap : Option Swap) : ComputeKernel :=
  let p := ProducerGeometry.layout c.producer
  let r := ProducerGeometry.regions
  if swap = some .inter then
    TypedInter.dotFirst .fp32 .fp32 .fp32 .fp32 r.query r.key r.gate r.output
      p.headStride p.timeStride scale p.T p.K p.BT p.BC p.BK p.NC
  else SourceBridge.interNew p r scale

/-- The diagonal-block stage kernel (K ≤ 256). -/
def intraKernel (c : Host.Dimensions) (scale : ℝ) (swap : Option Swap) : ComputeKernel :=
  let p := IntraGrid.layout c.producer c.intraBK
  let r := IntraGrid.regions
  if swap = some .intra then
    TypedIntra.scaleFirst .fp32 .fp32 .fp32 r.query r.key r.gate r.output
      p.headStride p.timeStride scale p.T p.K p.BT p.BC p.BK
  else SourceBridge.intraNew p r scale

/-- The split diagonal stage kernel (K > 256). -/
def splitKernel (c : Host.Dimensions) (scale : ℝ) (swap : Option Swap) : ComputeKernel :=
  let p := SplitGrid.layout c.split
  let r := SplitGrid.regions
  if swap = some .split then
    TypedSplit.scaleFirst .fp32 .fp32 .fp32 r.query r.key r.gate r.output
      p.headStride p.timeStride scale p.T p.K p.BT p.BC p.BK p.NC
  else SourceBridge.splitNew p r scale

/-- The merge stage kernel (K > 256). -/
def mergeKernel (c : Host.Dimensions) (swap : Option Swap) : ComputeKernel :=
  let p := MergeGrid.layout c.split
  if swap = some .merge then TypedMerge.loadFirst .fp32 "scratch" "attention" p.T p.BT p.BC p.NK
  else SourceBridge.mergeNew p "scratch" "attention"

/-- The output stage kernel. -/
def outputKernel (c : Host.Dimensions) (scale : ℝ) (swap : Option Swap) : ComputeKernel :=
  let p := OutputGrid.layout c.consumer
  let r := OutputGrid.regions
  if swap = some .output then
    TypedOutput.sumLeft .fp32 .fp32 .fp32 .fp32 .fp32 r.query r.value r.gate r.history r.output
      r.attention p.keyHead p.keyTime p.valueHead p.valueTime p.historyHead p.historyKey
      scale p.T p.K p.V p.BT p.BK p.BV
  else SourceBridge.outputNew p r scale

/-- The host's stage launches, in order, with at most one stage kernel replaced. -/
def launches (part : Part) (c : Host.Dimensions) (scale : ℝ) (swap : Option Swap) :
    List KernelLaunch :=
  match part with
  | .producer =>
    if c.K ≤ 256 then
      [gridLaunch (interKernel c scale swap) (ProducerGeometry.grid c.producer),
       gridLaunch (intraKernel c scale swap) (DiagonalGeometry.grid c.producer)]
    else
      [gridLaunch (interKernel c scale swap) (ProducerGeometry.grid c.producer),
       gridLaunch (splitKernel c scale swap) (SplitGeometry.grid c.split),
       gridLaunch (mergeKernel c swap) (DiagonalGeometry.grid c.split)]
  | .consumer =>
    [gridLaunch (outputKernel c scale swap) (OutputGrid.grid c.consumer)]

/-- The size of the large-K scratch. -/
def scratchCells (c : Host.Dimensions) : Nat := if c.K ≤ 256 then 0 else Host.scratchSize c

namespace IO.FP
/-- The whole flat tensors of the selected pipeline (the earlier public producer and
consumer IO). The producer also reads the attention matrix and the large-K scratch,
which the host zero-fills before its stages. -/
def io (part : Part) (c : Host.Dimensions) : ProgramIO Ext Ext :=
  match part with
  | .producer =>
    flat [⟨.fp32,[c.heads*c.T*c.K],"q"⟩,⟨.fp32,[c.heads*c.T*c.K],"k"⟩,
        ⟨.fp32,[c.heads*c.T*c.K],"g"⟩,⟨.fp32,[Host.attentionSize c],"attention"⟩,
        ⟨.fp32,[scratchCells c],"scratch"⟩]
      [⟨.fp32,[Host.attentionSize c],"attention"⟩] ["q","k","g","attention","scratch"]
  | .consumer =>
    flat [⟨.fp32,[c.heads*c.T*c.K],"q"⟩,⟨.fp32,[c.heads*c.T*c.K],"g"⟩,
        ⟨.fp32,[Host.outputSize c],"v"⟩,⟨.fp32,[c.heads*c.NT*c.K*c.V],"h"⟩,
        ⟨.fp32,[Host.attentionSize c],"attention"⟩]
      [⟨.fp32,[Host.outputSize c],"o"⟩] ["q","g","v","h","attention","o"]

/-- The host's zero fill of the attention matrix and of the scratch (producer). -/
def admissible (part : Part) (c : Host.Dimensions) (xs : (io part c).Inputs) : Prop :=
  match part, xs with
  | .producer, xs => (∀ j, xs ⟨3, by show 3 < 5; decide⟩ j = .fin 0) ∧
      ∀ j, xs ⟨4, by show 4 < 5; decide⟩ j = .fin 0
  | .consumer, _ => True
end IO.FP

section
variable (c : Host.Dimensions) (scale : ℝ)

/-- The original producer pipeline. -/
def originalInter : RoundedKernelPair.Program (IO.FP.io .producer c) (IO.FP.admissible .producer c) where
  launches := fun _ => launches .producer c scale none
  outputPrecision := ((IO.FP.io .producer c).outputs.map (·.dtype))

/-- The candidate computes the inter-block dot product first. -/
def candidateInter : RoundedKernelPair.Program (IO.FP.io .producer c) (IO.FP.admissible .producer c) where
  launches := fun _ => launches .producer c scale (some .inter)
  outputPrecision := ((IO.FP.io .producer c).outputs.map (·.dtype))

/-- The original producer pipeline. -/
def originalIntra : RoundedKernelPair.Program (IO.FP.io .producer c) (IO.FP.admissible .producer c) where
  launches := fun _ => launches .producer c scale none
  outputPrecision := ((IO.FP.io .producer c).outputs.map (·.dtype))

/-- The candidate applies the scale first in the diagonal block. -/
def candidateIntra : RoundedKernelPair.Program (IO.FP.io .producer c) (IO.FP.admissible .producer c) where
  launches := fun _ => launches .producer c scale (some .intra)
  outputPrecision := ((IO.FP.io .producer c).outputs.map (·.dtype))

/-- The original producer pipeline. -/
def originalSplit : RoundedKernelPair.Program (IO.FP.io .producer c) (IO.FP.admissible .producer c) where
  launches := fun _ => launches .producer c scale none
  outputPrecision := ((IO.FP.io .producer c).outputs.map (·.dtype))

/-- The candidate applies the scale first in the split diagonal block. -/
def candidateSplit : RoundedKernelPair.Program (IO.FP.io .producer c) (IO.FP.admissible .producer c) where
  launches := fun _ => launches .producer c scale (some .split)
  outputPrecision := ((IO.FP.io .producer c).outputs.map (·.dtype))

/-- The original producer pipeline. -/
def originalMerge : RoundedKernelPair.Program (IO.FP.io .producer c) (IO.FP.admissible .producer c) where
  launches := fun _ => launches .producer c scale none
  outputPrecision := ((IO.FP.io .producer c).outputs.map (·.dtype))

/-- The candidate loads the partial blocks first when merging. -/
def candidateMerge : RoundedKernelPair.Program (IO.FP.io .producer c) (IO.FP.admissible .producer c) where
  launches := fun _ => launches .producer c scale (some .merge)
  outputPrecision := ((IO.FP.io .producer c).outputs.map (·.dtype))

/-- The original consumer pipeline. -/
def originalOutput : RoundedKernelPair.Program (IO.FP.io .consumer c) (IO.FP.admissible .consumer c) where
  launches := fun _ => launches .consumer c scale none
  outputPrecision := ((IO.FP.io .consumer c).outputs.map (·.dtype))

/-- The candidate sums the output terms left first. -/
def candidateOutput : RoundedKernelPair.Program (IO.FP.io .consumer c) (IO.FP.admissible .consumer c) where
  launches := fun _ => launches .consumer c scale (some .output)
  outputPrecision := ((IO.FP.io .consumer c).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemInter (R : Rules) : Prop :=
  originalInter c scale ≡[R] candidateInter c scale

abbrev inequivalenceProblemInter (R : Rules) : Prop := ¬ equivalenceProblemInter c scale R

def equivalenceProblemIntra (R : Rules) : Prop :=
  originalIntra c scale ≡[R] candidateIntra c scale

abbrev inequivalenceProblemIntra (R : Rules) : Prop := ¬ equivalenceProblemIntra c scale R

def equivalenceProblemSplit (R : Rules) : Prop :=
  originalSplit c scale ≡[R] candidateSplit c scale

abbrev inequivalenceProblemSplit (R : Rules) : Prop := ¬ equivalenceProblemSplit c scale R

def equivalenceProblemMerge (R : Rules) : Prop :=
  originalMerge c scale ≡[R] candidateMerge c scale

abbrev inequivalenceProblemMerge (R : Rules) : Prop := ¬ equivalenceProblemMerge c scale R

def equivalenceProblemOutput (R : Rules) : Prop :=
  originalOutput c scale ≡[R] candidateOutput c scale

abbrev inequivalenceProblemOutput (R : Rules) : Prop := ¬ equivalenceProblemOutput c scale R

end

end
end VeriTile.Bench.Repairs.ChunkGlaFwd.RoundedFP
