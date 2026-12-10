import bench.tritonbench_g.chunk_retention_ops.FPEquiv
import bench.tritonbench_g.chunk_retention.Proofs.RoundedSourcePair
namespace VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelPacket
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 24000

theorem actual_pair (r : Rounding) (p : Plans) (a : Call) (s : State Ext) :
    FP.Structural.exec (RoundedKernelPair.backend r p) a.kernel s =
      FP.Structural.exec (RoundedKernelPair.backend r p) (PairIO.candidateKernel a) s ∧
    ∀ b,TraceSafe (RoundedKernelPair.backend r p) b a.kernel s ↔
      TraceSafe (RoundedKernelPair.backend r p) b (PairIO.candidateKernel a) s := by
  cases stage : a.stage
  case forwardOutput =>
    simpa only [Call.kernel,PairIO.candidateKernel,stage,KernelOutput.source_identity,
      PairIO.candidate_source_identity,ChunkRetention.Whole001.RoundedFP.source,
      if_true,if_false,Bool.false_eq_true] using
      ChunkRetention.Whole001.RoundedFP.pair r p (KernelOutput.shape a.shape) a.scale s
  all_goals simp [Call.kernel,PairIO.candidateKernel,stage]

theorem no_strong_refutation (a : Call) :
    ¬ ((original a).pair (candidate a)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,u,inb,cells,xs,hxs,safe,t,ar,rest⟩:=h
  let g:=programOf (PublicIO.launch Exact.back a)
  have hx : xs=[(a.kernel,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hxs
  have hy : Serialization ((candidate a).launches vals) [(PairIO.candidateKernel a,g)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  obtain ⟨_,v,br,o,j,act,ne⟩:=rest _ hy
  have eq : runSchedule (runs xs r plans) u=runSchedule (runs [(PairIO.candidateKernel a,g)] r plans) u := by
    rw [hx,runs_eq_runsOn,runs_eq_runsOn]
    change (FP.Structural.exec (RoundedKernelPair.backend r plans) a.kernel
      ((g.on a.kernel (RoundedKernelPair.backend r plans)).initial u)).bind some =
      (FP.Structural.exec (RoundedKernelPair.backend r plans) (PairIO.candidateKernel a)
      ((g.on a.kernel (RoundedKernelPair.backend r plans)).initial u)).bind some
    exact congrArg (fun x : Option (State Ext)=>x.bind some) (actual_pair r plans a _).1
  rw [ar,br] at eq
  cases eq
  exact ne rfl

#axiomsClean actual_pair
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.ChunkRetentionOps.Whole001.RoundedFP
