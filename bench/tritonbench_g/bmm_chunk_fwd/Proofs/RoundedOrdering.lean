import bench.tritonbench_g.bmm_chunk_fwd.FPEquiv
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence

namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open KernelInterface
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def source (v : Bool) (h : Host.Call) (c : Host.Config) :=
  if v then Kernels.indexCommutedKernel h c else Kernels.fp32Source h c
private def headIndex (v : Bool) (h : Host.Call) : ComputeStmt :=
  .assign .int [] "pid_h" (.alg (.sub .int .nil (.ref .int [] "pid_ch")
    (if v then .mul .int .nil (.castNatToInt (.constNat h.shape.groups)) (.ref .int [] "pid_c")
     else .mul .int .nil (.ref .int [] "pid_c") (.castNatToInt (.constNat h.shape.groups)))))
private theorem split_source (v : Bool) (h : Host.Call) (c : Host.Config) :
    (source v h c).surfaceBody = (source Bool.false h c).surfaceBody.take 22 ++
      headIndex v h :: (source Bool.false h c).surfaceBody.drop 23 := by
  cases v <;> rfl
private theorem index_run (M : Algebra Ext) (h : Host.Call) (s : State Ext) :
    step M (headIndex Bool.false h) s=step M (headIndex Bool.true h) s := by
  cases hp : s.regs .int [] "pid_ch" <;> cases hc : s.regs .int [] "pid_c" <;>
    simp [headIndex,step,evalExpr,evalOp_unfold,hp,hc,numeric,Option.bind]
  congr 1
  funext i
  simp [FP.Structural.bop,Int.mul_comm]

theorem same_source (M : Algebra Ext) (h : Host.Call) (c : Host.Config) (s : State Ext) :
    exec M (source Bool.false h c) s=exec M (source Bool.true h c) s ∧
    ∀ b,TraceSafe M b (source Bool.false h c) s ↔ TraceSafe M b (source Bool.true h c) s := by
  constructor
  · change run M (source Bool.false h c).surfaceBody s=run M (source Bool.true h c).surfaceBody s
    conv_lhs => rw [split_source Bool.false h c]
    conv_rhs => rw [split_source Bool.true h c]
    rw [run_append,run_append]
    simp only [run,index_run]
  · intro b
    change Safety.traceSafeList M b (source Bool.false h c).surfaceBody s ↔ Safety.traceSafeList M b (source Bool.true h c).surfaceBody s
    conv_lhs => rw [split_source Bool.false h c]
    conv_rhs => rw [split_source Bool.true h c]
    rw [Safety.traceSafeList_append,Safety.traceSafeList_append]
    have safe (s : State Ext) : Safety.stepSafe M b (headIndex Bool.false h) s ↔ Safety.stepSafe M b (headIndex Bool.true h) s := by
      simp [headIndex,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold]
    simp only [Safety.traceSafeList_cons,index_run,safe]


/-- Recover the original selected main order, preserve it in the candidate,
and leave the causal-cleanup order unchanged. The empty launch is also retained. -/
theorem no_strong_refutation (p : Parameters) (c : Host.Config) :
    ¬ ((original p c).pair (candidate p c)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let left:=Kernels.fp32Source (parameters p) c
  let right:=Kernels.indexCommutedKernel (parameters p) c
  change Serialization (launches left p c) xs at hxs
  by_cases empty : p.shape.outputSize=0
  · have ex : xs=[] := (serialization_nil_iff _).mp (by simpa only [launches,if_pos empty] using hxs)
    have hy : Serialization ((candidate p c).launches vals) [] := by
      change Serialization (launches right p c) []
      simp only [launches,if_pos empty]
      exact .nil
    obtain ⟨_,b,br,o,j,active,ne⟩:=rest [] hy
    subst xs
    change some s=some a at ar
    change some s=some b at br
    cases ar
    cases br
    exact ne rfl
  · rw [launches,if_neg empty] at hxs
    obtain ⟨ps,tail,perm,ht,eq⟩ := (serialization_cons_iff _ _ _).mp hxs
    let ys:=(ps.map fun p=>(right,p))++tail
    have hy : Serialization ((candidate p c).launches vals) ys := by
      change Serialization (launches right p c) ys
      rw [launches,if_neg empty]
      exact (serialization_cons_iff _ _ _).mpr ⟨ps,tail,perm,ht,rfl⟩
    obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
    change xs=ps.map (fun p=>(left,p))++tail at eq
    have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
      rw [runs_eq_runsOn,runs_eq_runsOn,eq]
      simp only [ys,runsOn,List.map_append,runSchedule_append,List.map_map,Function.comp_def]
      rw [(schedule_congruence (fun p:LaunchProgram=>p.on left (RoundedKernelPair.backend r plans))
        (fun p:LaunchProgram=>p.on right (RoundedKernelPair.backend r plans))
        (fun j t=>(same_source _ (parameters p) c ((j.on left (RoundedKernelPair.backend r plans)).initial t)).1)
        (fun j t b=>(same_source _ (parameters p) c ((j.on left (RoundedKernelPair.backend r plans)).initial t)).2 b) ps s).1]
    rw [ar,br] at same
    cases same
    exact ne rfl

#axiomsClean same_source
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
