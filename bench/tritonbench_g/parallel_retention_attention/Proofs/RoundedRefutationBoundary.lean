import bench.tritonbench_g.parallel_retention_attention.Proofs.RoundedSourcePair
import bench.tritonbench_g.parallel_retention_attention.FPEquiv
namespace VeriTile.Bench.Repairs.ParallelRetentionAttention.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Kernel
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000

theorem no_strong_refutation_forward (s : Shape) (tile : Tile) :
    ¬ ((originalForward s tile).pair (candidateForward s tile)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,u,inb,cells,xs,hxs,safe,t,ar,rest⟩:=h
  let a := (PublicIO.forwardInvocation Ext s tile).kernel
  let z := (Fused.forwardInvocation (α:=Ext) s tile).kernel
  let g:=programOf (PublicIO.forwardInvocation Ext s tile)
  have hx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hxs
  have hy : Serialization ((candidateForward s tile).launches vals) [(z,g)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  obtain ⟨_,v,br,o,j,act,ne⟩:=rest _ hy
  have eq : runSchedule (runs xs r plans) u=runSchedule (runs [(z,g)] r plans) u := by
    rw [hx,runs_eq_runsOn,runs_eq_runsOn]
    change (FP.Structural.exec (RoundedKernelPair.backend r plans) a
      ((g.on a (RoundedKernelPair.backend r plans)).initial u)).bind some =
      (FP.Structural.exec (RoundedKernelPair.backend r plans) z
      ((g.on a (RoundedKernelPair.backend r plans)).initial u)).bind some
    exact congrArg (fun x : Option (State Ext)=>x.bind some) (forward_run _ (config s 128) _)
  rw [ar,br] at eq
  cases eq
  exact ne rfl

theorem no_strong_refutation_backward (s : Shape) (tile : Tile) :
    ¬ ((originalBackward s tile).pair (candidateBackward s tile)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,u,inb,cells,xs,hxs,safe,t,ar,rest⟩:=h
  let a := (PublicIO.backwardInvocation Ext s tile).kernel
  let z := (Fused.backwardInvocation (α:=Ext) s tile).kernel
  let g:=programOf (PublicIO.backwardInvocation Ext s tile)
  have hx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hxs
  have hy : Serialization ((candidateBackward s tile).launches vals) [(z,g)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  obtain ⟨_,v,br,o,j,act,ne⟩:=rest _ hy
  have eq : runSchedule (runs xs r plans) u=runSchedule (runs [(z,g)] r plans) u := by
    rw [hx,runs_eq_runsOn,runs_eq_runsOn]
    change (FP.Structural.exec (RoundedKernelPair.backend r plans) a
      ((g.on a (RoundedKernelPair.backend r plans)).initial u)).bind some =
      (FP.Structural.exec (RoundedKernelPair.backend r plans) z
      ((g.on a (RoundedKernelPair.backend r plans)).initial u)).bind some
    exact congrArg (fun x : Option (State Ext)=>x.bind some)
      (shell_run _ (decodedBackwardConfig s (PublicIO.programIds s tile)) "dq" _)
  rw [ar,br] at eq
  cases eq
  exact ne rfl

#axiomsClean no_strong_refutation_forward
#axiomsClean no_strong_refutation_backward
end
end VeriTile.Bench.Repairs.ParallelRetentionAttention.RoundedFP
