import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.fast_ce_loss.Proofs.SourceEquivalence
import bench.tritonbench_g.fast_ce_loss.IO

/-! Public rounded-real FP equivalence for one program of the whole-row forward,
chunked forward and backward cross-entropy kernels and their index-commuted
candidates.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.FastCeLoss.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open KernelSource
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The selected kernel and its program. -/
inductive Selected
  | forward (row : Nat)
  | chunked (row chunk : Nat)
  | backward (row chunk : Nat)

namespace IO.FP
/-- The label and logits of the program's row, and its LSE and loss cells forward,
or its logits gradient block backward. -/
def io (p : Parameters) (k : Selected) : ProgramIO Ext Ext :=
  match k with
  | .forward row => windows (PublicIO.forwardIO Exact.back id id p row 0 Bool.false Bool.true)
  | .chunked row chunk => windows (PublicIO.forwardIO Exact.back id id p row chunk Bool.true Bool.true)
  | .backward row chunk => windows (PublicIO.backwardIO Exact.back id id p row chunk Bool.true)

/-- No condition beyond the call. -/
def admissible (p : Parameters) (k : Selected) (_xs : (io p k).Inputs) : Prop :=
  True
end IO.FP

section
variable (p : Parameters) (row chunk : Nat)

/-- The whole-row forward source. -/
def originalForward : RoundedKernelPair.Program (IO.FP.io p (.forward row)) (IO.FP.admissible p (.forward row)) where
  launches := fun _ => [.ofJobs (forward p) [PublicIO.forwardInvocation Exact.back p row 0 Bool.false]]
  outputPrecision := ((IO.FP.io p (.forward row)).outputs.map (·.dtype))

/-- The whole-row forward candidate commutes the integer index product. -/
def candidateForward : RoundedKernelPair.Program (IO.FP.io p (.forward row)) (IO.FP.admissible p (.forward row)) where
  launches := fun _ => [.ofJobs (SourceEquivalence.forwardProgram Bool.true p).kernel [PublicIO.forwardInvocation Exact.back p row 0 Bool.false]]
  outputPrecision := ((IO.FP.io p (.forward row)).outputs.map (·.dtype))

/-- The chunked forward source. -/
def originalChunked : RoundedKernelPair.Program (IO.FP.io p (.chunked row chunk)) (IO.FP.admissible p (.chunked row chunk)) where
  launches := fun _ => [.ofJobs (chunked p) [PublicIO.forwardInvocation Exact.back p row chunk Bool.true]]
  outputPrecision := ((IO.FP.io p (.chunked row chunk)).outputs.map (·.dtype))

/-- The chunked forward candidate commutes the integer index product. -/
def candidateChunked : RoundedKernelPair.Program (IO.FP.io p (.chunked row chunk)) (IO.FP.admissible p (.chunked row chunk)) where
  launches := fun _ => [.ofJobs (SourceEquivalence.chunkedProgram Bool.true p).kernel [PublicIO.forwardInvocation Exact.back p row chunk Bool.true]]
  outputPrecision := ((IO.FP.io p (.chunked row chunk)).outputs.map (·.dtype))

/-- The backward source. -/
def originalBackward : RoundedKernelPair.Program (IO.FP.io p (.backward row chunk)) (IO.FP.admissible p (.backward row chunk)) where
  launches := fun _ => [.ofJobs (backward p) [PublicIO.backwardInvocation Exact.back p row chunk]]
  outputPrecision := ((IO.FP.io p (.backward row chunk)).outputs.map (·.dtype))

/-- The backward candidate commutes the integer index product. -/
def candidateBackward : RoundedKernelPair.Program (IO.FP.io p (.backward row chunk)) (IO.FP.admissible p (.backward row chunk)) where
  launches := fun _ => [.ofJobs (SourceEquivalence.backwardProgram Bool.true p).kernel [PublicIO.backwardInvocation Exact.back p row chunk]]
  outputPrecision := ((IO.FP.io p (.backward row chunk)).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemForward (R : Rules) : Prop :=
  originalForward p row ≡[R] candidateForward p row

abbrev inequivalenceProblemForward (R : Rules) : Prop := ¬ equivalenceProblemForward p row R

def equivalenceProblemChunked (R : Rules) : Prop :=
  originalChunked p row chunk ≡[R] candidateChunked p row chunk

abbrev inequivalenceProblemChunked (R : Rules) : Prop := ¬ equivalenceProblemChunked p row chunk R

def equivalenceProblemBackward (R : Rules) : Prop :=
  originalBackward p row chunk ≡[R] candidateBackward p row chunk

abbrev inequivalenceProblemBackward (R : Rules) : Prop := ¬ equivalenceProblemBackward p row chunk R

end

end
end VeriTile.Bench.Repairs.FastCeLoss.RoundedFP
