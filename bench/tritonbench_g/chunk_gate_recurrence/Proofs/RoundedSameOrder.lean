import bench.tritonbench_g.chunk_gate_recurrence.Proofs.RoundedSourcePair
namespace VeriTile.Bench.Repairs.ChunkGateRecurrence.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelProgram ProgramPair
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 24000

theorem no_strong_refutation (kind : KernelProgram.Kind) (c : Shape) (s : SeedStrides) (seed : Bool) (p : Program c) :
    ¬ ((original kind c s seed p).pair (candidate kind c s seed p)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,u,inb,cells,xs,hxs,safe,t,ar,rest⟩:=h
  let a:=source kind c s seed
  let z:=candidateSource kind c s seed
  let g:=programOf (ChunkGateRecurrence.IO.launch Exact.back kind c s seed p)
  have hx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hxs
  have hy : Serialization ((candidate kind c s seed p).launches vals) [(z,g)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  obtain ⟨_,v,br,o,j,act,ne⟩:=rest _ hy
  have eq : runSchedule (runs xs r plans) u=runSchedule (runs [(z,g)] r plans) u := by
    rw [hx,runs_eq_runsOn,runs_eq_runsOn]
    change (FP.Structural.exec (model r plans) a ((g.on a (model r plans)).initial u)).bind some =
      (FP.Structural.exec (model r plans) z ((g.on a (model r plans)).initial u)).bind some
    rw [(actual_source r plans kind c s seed _).1]
  rw [ar,br] at eq
  cases eq
  exact ne rfl
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.ChunkGateRecurrence.RoundedFP
