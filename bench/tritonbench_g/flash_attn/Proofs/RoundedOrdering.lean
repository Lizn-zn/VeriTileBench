import bench.tritonbench_g.flash_attn.FPEquiv
import bench.tritonbench_g.flash_attn.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.FlashAttnScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FlashAttn FlashAttn.ActualSource
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 30000

theorem same_source (M : Algebra Ext) (x : Layout) (s : State Ext) :
    exec M (ActualSource.kernel (parameters x)) s=exec M (ActualSource.indexCommuted (parameters x)) s ∧
    ∀ bounds,TraceSafe M bounds (ActualSource.kernel (parameters x)) s ↔
      TraceSafe M bounds (ActualSource.indexCommuted (parameters x)) s :=
  ⟨(IndexPair.runs M (parameters x) s).symm,fun b=>(IndexPair.safe M b (parameters x) s).symm⟩

/-- Runtime scale bindings are retained through identical actual CTA order.
This excludes a strong refutation but is not an arbitrary-order result. -/
theorem no_strong_refutation (x : Layout) (scale : Ext) :
    ¬ ((original x scale).pair (candidate x scale)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let left:=ActualSource.kernel (parameters x)
  let right:=ActualSource.indexCommuted (parameters x)
  obtain ⟨ps,perm,eq⟩ := (serialization_launch
    (KernelLaunch.ofInvocations left (jobs left x scale)) xs).mp hxs
  let ys:=ps.map fun p=>(right,p)
  have hy : Serialization ((candidate x scale).launches vals) ys := by
    apply (serialization_launch _ _).mpr
    refine ⟨ps,?_,rfl⟩
    simpa [KernelLaunch.ofInvocations,jobs,job,programOf,List.map_map,Function.comp_def,left,right] using perm
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (schedule_congruence (fun p:LaunchProgram=>p.on left (RoundedKernelPair.backend r plans))
      (fun p:LaunchProgram=>p.on right (RoundedKernelPair.backend r plans))
      (fun p t=>(same_source _ x ((p.on left (RoundedKernelPair.backend r plans)).initial t)).1)
      (fun p t b=>(same_source _ x ((p.on left (RoundedKernelPair.backend r plans)).initial t)).2 b) ps s).1
  rw [ar,br] at same
  cases same
  exact ne rfl
#axiomsClean same_source
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.FlashAttnScalarABIChecked.RoundedFP
