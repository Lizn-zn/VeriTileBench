import bench.tritonbench_g.context_attn_nopad.FPEquiv
import bench.tritonbench_g.context_attn_nopad.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.ContextAttnNopad.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.ContextAttnNopad Host
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000

theorem same_source (M : Algebra Ext) (c : Call) (r : Regions) (s : State Ext) :
    exec M (KernelOnly.kernel c r) s=exec M (blockStartReusedFP32 c.layout r c.scale) s ∧
    ∀ bounds,TraceSafe M bounds (KernelOnly.kernel c r) s ↔
      TraceSafe M bounds (blockStartReusedFP32 c.layout r c.scale) s :=
  ⟨SourcePair.same_run M c.layout r c.scale s,fun b=>SourcePair.same_safe M b c.layout r c.scale s⟩

/-- Legacy's source comparison is valid directly on the current rounded
backend. This rules out a strong refutation, but does not assert independence
of different CTA orders when mutable inputs overlap output. -/
theorem no_strong_refutation (c : Call) (r : Regions) :
    ¬ ((original c r).pair (candidate c r)).Inequivalent := by
  intro claim
  obtain ⟨rd,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  obtain ⟨ps,perm,eq⟩ := (serialization_launch
    (KernelLaunch.ofInvocations (KernelOnly.kernel c r) (jobs c r)) xs).mp hxs
  let right := blockStartReusedFP32 c.layout r c.scale
  let ys:=ps.map fun p=>(right,p)
  have hy : Serialization ((candidate c r).launches vals) ys := by
    apply (serialization_launch _ _).mpr
    exact ⟨ps,perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs rd plans) s=runSchedule (runs ys rd plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (schedule_congruence (fun p:LaunchProgram=>p.on (KernelOnly.kernel c r) (RoundedKernelPair.backend rd plans))
      (fun p:LaunchProgram=>p.on right (RoundedKernelPair.backend rd plans))
      (fun p t=>(same_source _ c r ((p.on (KernelOnly.kernel c r) (RoundedKernelPair.backend rd plans)).initial t)).1)
      (fun p t b=>(same_source _ c r ((p.on (KernelOnly.kernel c r) (RoundedKernelPair.backend rd plans)).initial t)).2 b) ps s).1
  rw [ar,br] at same
  cases same
  exact ne rfl
#axiomsClean same_source
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.ContextAttnNopad.KernelOnly.RoundedFP
