import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Outputs
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.SafeTraces
import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.WholeFrame
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
open scoped VeriTile.Spec

def source (candidate : Bool) : ComputeKernel :=
  if candidate then candidateSource else originalSource

def pipeline {α : Type} (M : Algebra α) (candidate : Bool)
    (allowed : (io α).Inputs → Prop) :
    ProgramIO.Implementation (io α) (fun vals => admissible vals ∧ allowed vals) .exactCells where
  schedule := fun _ => [{kernel := source candidate,backend := model M,pids := fun _ => 0}]
  observe := fun _ _ => id

theorem equivalent {α : Type} [Inhabited α] (M : Algebra α)
    (allowed : (io α).Inputs → Prop) :
    (pipeline M Bool.false allowed).Equivalent (pipeline M Bool.true allowed) := by
  intro vals _ bounds boundedIO initial _
  change (io α).InBounds bounds vals at boundedIO
  have wide := capacity_io vals bounds boundedIO
  let job : Invocation α := {kernel := source Bool.false,backend := model M,pids := fun _ => 0}
  let seed := job.initial initial
  obtain ⟨left⟩ : Nonempty (OriginalTrace M seed) := ⟨originalTrace M seed⟩
  obtain ⟨right⟩ : Nonempty (CandidateTrace M seed) := ⟨candidateTrace M seed⟩
  refine ⟨?_,?_,left.states 290,right.states 290,?_,?_,?_,?_,?_⟩
  · simp [pipeline,ProgramIO.Implementation.toProgramIO,ProgramIO.Implementation.toVariant,ProgramIO.Implementation.relativeVariant,ProgramIO.Variant.toProgramIO,scheduleSafe_singleton,Invocation.Safe,TraceSafe,source]
    exact original_trace_safe M bounds wide seed left
  · simp [pipeline,ProgramIO.Implementation.toProgramIO,ProgramIO.Implementation.toVariant,ProgramIO.Implementation.relativeVariant,ProgramIO.Variant.toProgramIO,scheduleSafe_singleton,Invocation.Safe,TraceSafe,source]
    exact candidate_trace_safe M bounds wide seed right
  · simpa [pipeline,ProgramIO.Implementation.toProgramIO,ProgramIO.Implementation.toVariant,ProgramIO.Implementation.relativeVariant,ProgramIO.Variant.toProgramIO,source,runSchedule_singleton,Invocation.run,FP.Structural.exec] using original_trace_run M seed left
  · simpa [pipeline,ProgramIO.Implementation.toProgramIO,ProgramIO.Implementation.toVariant,ProgramIO.Implementation.relativeVariant,ProgramIO.Variant.toProgramIO,source,runSchedule_singleton,Invocation.run,FP.Structural.exec] using candidate_trace_run M seed right
  · intro o j _
    have only : o=(0 : Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id ((left.states 290).mem "out" (TileShape.linearIndex [16384] j))=
      mapCell id ((right.states 290).mem "out" (TileShape.linearIndex [16384] j))
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using
      congrArg (mapCell id) (outputs_equal M seed left right j.1)
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    simpa only [seed,Invocation.initial_mem] using original_trace_frame M seed left vals q offset outside
  · intro q offset outside
    change (io α).Outside vals q offset at outside
    simpa only [seed,Invocation.initial_mem] using candidate_trace_frame M seed right vals q offset outside
#axiomsClean equivalent
end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
