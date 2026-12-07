import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Exact
import bench.tritonbench_g.triton_argmax.Proofs.JITProgramPair

/-! Public rounded-real FP equivalence for the two-stage global argmax and the
dimension argmax, each against its shift-strength-reduced candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax
open Source
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The scratch format, first-grid size and index width of a global call. -/
structure GlobalCall where
  casts : Request.Casts
  kind : Request.Kind
  binding : BoundSource.Binding casts kind
  config : GlobalConfig
  index64 : Bool

/-- The input row and initialized index window, the first-grid value and index
scratch, and the selected index, as in the source call. -/
@[reducible] def globalIO (g : GlobalCall) : ProgramIO Ext Ext where
  inputs := [⟨.real, [g.config.size], BoundSource.X⟩,
    ⟨.int, [g.config.midBlock], Region.cast BoundSource.I⟩]
  outputs := [⟨.int, [1], Region.cast BoundSource.O⟩]
  scratch := [⟨JITIO.scratchType g.binding, [g.config.blocks], BoundSource.V⟩,
    ⟨.int, [g.config.blocks], Region.cast BoundSource.I⟩]
  buffers := [BoundSource.X, BoundSource.V, Region.cast BoundSource.I, Region.cast BoundSource.O]
  read := Fin.cases (fun _ j => j.1.val)
    (Fin.cases (fun _ j => j.1.val) (fun i => Fin.elim0 i))
  inputMask := fun _ _ _ => True
  write := fun _ _ _ => 0
  outputMask := fun _ _ _ => True
  scratchWrite := Fin.cases (fun _ j => j.1.val)
    (Fin.cases (fun _ j => j.1.val) (fun i => Fin.elim0 i))
  scratchMask := fun _ _ _ => True
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The index window starts at zero, as the source call initializes it. -/
def Initialized (g : GlobalCall) (xs : (globalIO g).Inputs) : Prop :=
  ∀ j : Fin g.config.midBlock, xs 1 (j, PUnit.unit) = (0 : Int)

/-- The input tensor and the index of each reduced row. -/
def dimensionIO (c : DimConfig) : ProgramIO Ext Ext where
  inputs := [⟨.real,[c.outer,c.extent,c.inner],BoundSource.X⟩]
  outputs := [⟨.int,[c.outer,c.inner],Region.cast BoundSource.O⟩]
  scratch := []
  buffers := [BoundSource.X,Region.cast BoundSource.O]
  read := Fin.cases (fun _ j => j.1.val*c.extent*c.inner+j.2.1.val*c.inner+j.2.2.1.val) (fun i => Fin.elim0 i)
  inputMask := fun _ _ _ => True
  write := Fin.cases (fun _ j => j.1.val*c.inner+j.2.1.val) (fun i => Fin.elim0 i)
  outputMask := fun _ _ _ => True
  scratchWrite := fun i => Fin.elim0 i
  scratchMask := fun i => Fin.elim0 i
  schedule := fun _ => []
  encode := id
  observe := fun _ _ => id

/-- The selected call. -/
inductive Selected
  | global (g : GlobalCall)
  | dimension (c : DimConfig) (index64 : Bool)

/-- Every first-stage program with its host scalars, then the second stage. -/
def stages (first second : ComputeKernel) (c : GlobalConfig) : List KernelLaunch :=
  [.ofInvocations first ((List.range c.blocks).map (JITIO.firstLaunch Exact.back first c.size 0)),
   .ofInvocations second [JITIO.secondLaunch Exact.back second c.blocks]]

/-- Every dimension program with its host scalars. -/
def dimensionLaunch (kernel : ComputeKernel) (c : DimConfig) : KernelLaunch :=
  .ofInvocations kernel ((BoundSource.groups c).map fun job =>
    JITIO.dimensionLaunch Exact.back kernel c.outer c.extent c.inner 0 (job.1*c.inner+job.2))

namespace IO.FP
/-- The input row, initialized index window, scratch and selected index of a global
call, or the input tensor and row indices of a dimension call. -/
def io (k : Selected) : ProgramIO Ext Ext :=
  match k with
  | .global g => globalIO g
  | .dimension c _ => dimensionIO c

/-- The existing block, grid-cover and initialized-index conditions of a global
call, and the nonempty reduced axis of a dimension call. -/
def admissible (k : Selected) (xs : (io k).Inputs) : Prop :=
  match k, xs with
  | .global g, xs => 0 < g.config.block ∧ 0 < g.config.midBlock ∧
      (∀ pid, pid < g.config.blocks → pid * g.config.block < g.config.size) ∧
      Initialized g xs
  | .dimension c _, _ => 0 < c.extent
end IO.FP

section
variable (g : GlobalCall) (c : DimConfig) (index64 : Bool)

/-- The two-stage global argmax over its complete first grid. -/
def originalGlobal : RoundedKernelPair.Program (IO.FP.io (.global g)) (IO.FP.admissible (.global g)) where
  launches := fun _ => stages (JITBinding.first g.binding g.config g.index64) (JITBinding.second g.binding g.config) g.config
  outputPrecision := ((IO.FP.io (.global g)).outputs.map (·.dtype))

/-- The candidate's first stage uses BLOCK_SIZE=1024 shift strength reduction. -/
def candidateGlobal : RoundedKernelPair.Program (IO.FP.io (.global g)) (IO.FP.admissible (.global g)) where
  launches := fun _ => stages (JITProgramPair.candidateFirst g.binding g.config g.index64) (JITBinding.second g.binding g.config) g.config
  outputPrecision := ((IO.FP.io (.global g)).outputs.map (·.dtype))

/-- The dimension argmax over every program of its grid. -/
def originalDimension : RoundedKernelPair.Program (IO.FP.io (.dimension c index64)) (IO.FP.admissible (.dimension c index64)) where
  launches := fun _ => [dimensionLaunch (JITSource.argmax_kernel_repairedKernel BoundSource.X BoundSource.O 128 128 index64) c]
  outputPrecision := ((IO.FP.io (.dimension c index64)).outputs.map (·.dtype))

/-- The candidate uses shift strength reduction on the 128-row tiles. -/
def candidateDimension : RoundedKernelPair.Program (IO.FP.io (.dimension c index64)) (IO.FP.admissible (.dimension c index64)) where
  launches := fun _ => [dimensionLaunch (JITCandidate.argmax_kernel_shiftedKernel BoundSource.X BoundSource.O 128 128 index64) c]
  outputPrecision := ((IO.FP.io (.dimension c index64)).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblemGlobal (R : Rules) : Prop :=
  originalGlobal g ≡[R] candidateGlobal g

abbrev inequivalenceProblemGlobal (R : Rules) : Prop := ¬ equivalenceProblemGlobal g R

def equivalenceProblemDimension (R : Rules) : Prop :=
  originalDimension c index64 ≡[R] candidateDimension c index64

abbrev inequivalenceProblemDimension (R : Rules) : Prop := ¬ equivalenceProblemDimension c index64 R

end

end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
