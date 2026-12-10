import bench.tritonbench_g.triton_linear_activation.FPEquiv
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelContract
noncomputable section
set_option maxHeartbeats 3000000
set_option maxRecDepth 20000
def prog (pid : Nat) : LaunchProgram := {pids:=fun _=>pid,setPids:=fun ax=>ax==0}

theorem no_strong_refutation (mode : Mode) (p : Parameters) (pid : Nat) :
    ¬ ((original mode p pid).pair (candidate mode p pid)).Inequivalent := by
  intro h
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,t,ar,rest⟩:=h
  let a:=source mode p
  let z:=CandidateSource.source mode p
  let g:=prog pid
  have hx : xs=[(a,g)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hxs
  have hy : Serialization ((candidate mode p pid).launches vals) [(z,g)] :=
    (RoundedKernelPair.serialization_one_program _ _ _).mpr rfl
  obtain ⟨_,v,br,o,j,act,ne⟩:=rest _ hy
  let A:=RoundedKernelPair.backend r plans
  have eq : runSchedule (runs xs r plans) s=runSchedule (runs [(z,g)] r plans) s := by
    rw [hx,runs_eq_runsOn,runs_eq_runsOn]
    change (FP.Structural.exec A a ((g.on a A).initial s)).bind some =
      (FP.Structural.exec A z ((g.on a A).initial s)).bind some
    rw [Pair.kernel_run A mode p]
  rw [ar,br] at eq
  cases eq
  exact ne rfl

#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.TritonLinearActivation.RoundedFP
