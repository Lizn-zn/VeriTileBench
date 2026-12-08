import bench.bug_detection.RoundedKernelPair
import bench.support.FP.Rounded.Launch
import bench.support.FP.Rounded.Algorithm
import bench.tritonbench_g.chunk_gated_attention.Proofs.SourcePair
import bench.tritonbench_g.chunk_gated_attention.IO

/-! Public rounded-real FP equivalence for the complete launch plans of the two
chunk-gated attention kernels: the recurrent inner kernel with its sum-left
candidate, and the chunk prefix kernel with its index-first candidate.
The earlier model-specific specification is preserved in
Proofs/LegacyFPEquiv.lean. -/

namespace VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.Repairs.ChunkGatedAttention
open VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.SourcePair
open VeriTile.Bench.TritonBenchG.ChunkGatedAttention
open scoped VeriTile.Spec
noncomputable section
set_option autoImplicit false

/-- The two kernels of the task: the recurrent inner kernel and the chunk prefix
kernel, each with its host configuration. -/
inductive Stage where
  | inner (c : HostFP.Inner)
  | cumulative (c : HostFP.Cumulative)

/-- One launch of the plan's kernel over the plan's lanes on axis 0. -/
def planLaunch (kernel : Nat → ComputeKernel) (plan : LaunchPlan.Item) : KernelLaunch :=
  ⟨kernel plan.base, (List.range plan.size).map fun lane =>
    { pids := fun ax => if ax = 0 then lane else 0,
      numPids := some fun ax => if ax = 0 then plan.size else 1 }⟩

/-- The inner kernel's regions, fixed to the literal roles of the typed source. -/
def innerRegions : RealHProgram.Regions := ⟨"k", "v", "g", "h", "h0", "ht"⟩

namespace IO.FP
/-- The flat FP32 windows of the selected kernel's existing Algorithm IO (they span the
complete plan and do not depend on the program ids), with the source's literal
regions. -/
def io (s : Stage) : ProgramIO Ext Ext :=
  match s with
  | .inner c =>
      ofAlgorithmAt
        (RealInterface.innerIO (HostShape.recurrent c.T c.K c.V c.BT c.BK c.BV) c.heads c.K c.V
          innerRegions c.gateK c.hasSeed c.storeFinal).toAlgorithmMemoryIO
        (fun _ => 0) (fun _ => .fp32) (fun _ => .fp32)
  | .cumulative c =>
      ofAlgorithmAt
        (RealInterface.prefixIO (HostShape.cumulative c.T c.S c.BT c.BS) c.heads c.T c.S
          "s" "o").toAlgorithmMemoryIO
        (fun _ => 0) (fun _ => .fp32) (fun _ => .fp32)

/-- No condition on the inputs. -/
def admissible (s : Stage) (_xs : (io s).Inputs) : Prop :=
  True
end IO.FP

section
variable (s : Stage)

/-- The original source. -/
def original : RoundedKernelPair.Program (IO.FP.io s) (IO.FP.admissible s) where
  launches := fun _ => match s with
    | .inner c => c.plans.map (planLaunch fun base => (innerOriginal c base).kernel)
    | .cumulative c => c.plans.map (planLaunch fun base => (prefixOriginal c base).kernel)
  outputPrecision := ((IO.FP.io s).outputs.map (·.dtype))

/-- The inner candidate adds the carry and the dot on the left; the prefix candidate
multiplies its signed address index first. -/
def candidate : RoundedKernelPair.Program (IO.FP.io s) (IO.FP.admissible s) where
  launches := fun _ => match s with
    | .inner c => c.plans.map (planLaunch fun base => (innerSumLeft c base).kernel)
    | .cumulative c => c.plans.map (planLaunch fun base => (prefixIndexFirst c base).kernel)
  outputPrecision := ((IO.FP.io s).outputs.map (·.dtype))

abbrev Rules := RoundedKernelPair.Rules

def equivalenceProblem (R : Rules) : Prop :=
  original s ≡[R] candidate s

abbrev inequivalenceProblem (R : Rules) : Prop := ¬ equivalenceProblem s R

end

end
end VeriTile.Bench.Repairs.ChunkGatedAttention.KernelOnly.RoundedFP
