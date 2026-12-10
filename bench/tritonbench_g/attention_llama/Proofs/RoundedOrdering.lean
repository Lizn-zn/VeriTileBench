import bench.tritonbench_g.attention_llama.Proofs.RoundedNormalizer
namespace VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Source
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

theorem range_run (r : Rounding) (plans : Plans) (c : Config) (start stop stride : Nat) (s : State Ext) :
  range (M r plans) "start_n" start stop stride (parts c).body s =
    range (M r plans) "start_n" start stop stride (CarrySource.parts c).body s := by
  apply range_congr_on_reachable
  intro cur t _ _ _
  exact body_run r plans c _

theorem range_safe (r : Rounding) (plans : Plans) (c : Config) (b : RegionName→Nat) (start stop stride : Nat) (s : State Ext) :
  Safety.rangeSafe (M r plans) b "start_n" start stop stride (parts c).body s ↔
    Safety.rangeSafe (M r plans) b "start_n" start stop stride (CarrySource.parts c).body s := by
  induction start using (measure (fun i : Nat => stop-i)).wf.induction generalizing s with
  | h cur ih =>
    rw [Safety.rangeSafe_unfold,Safety.rangeSafe_unfold]
    by_cases hz : stride=0
    · simp [hz]
    by_cases hc : cur<stop
    · simp only [hz,if_false,hc,if_true,←body_safe,←body_run]
      cases he : run (M r plans) (parts c).body (s.setReg "start_n" .nat [] (fun _=>cur)) with
      | none => rfl
      | some t =>
        simp only []
        rw [ih (cur+stride) (by simp_wf;omega) t]
    · simp [hz,hc]

theorem iter_run (r : Rounding) (plans : Plans) (c : Config) (s : State Ext) :
  step (M r plans) (.forRangeDyn "start_n" (.constNat 0) (.ref .nat [] "block_n_end") (.constNat 64) (parts c).body) s =
    step (M r plans) (.forRangeDyn "start_n" (.constNat 0) (.ref .nat [] "block_n_end") (.constNat 64) (CarrySource.parts c).body) s := by
  simp [step,evalOp_unfold,range_run]

theorem iter_safe (r : Rounding) (plans : Plans) (c : Config) (b : RegionName→Nat) (s : State Ext) :
  Safety.stepSafe (M r plans) b (.forRangeDyn "start_n" (.constNat 0) (.ref .nat [] "block_n_end") (.constNat 64) (parts c).body) s ↔
    Safety.stepSafe (M r plans) b (.forRangeDyn "start_n" (.constNat 0) (.ref .nat [] "block_n_end") (.constNat 64) (CarrySource.parts c).body) s := by
  simp [Safety.stepSafe_unfold,evalOp_unfold,range_safe]

theorem same_source (r : Rounding) (plans : Plans) (c : Config) (s : State Ext) :
  exec (M r plans) (Source.kernel c) s = exec (M r plans) (CarrySource.kernel c) s ∧
  ∀ b,TraceSafe (M r plans) b (Source.kernel c) s ↔ TraceSafe (M r plans) b (CarrySource.kernel c) s := by
  constructor
  · change run (M r plans) (Source.kernel c).surfaceBody s = run (M r plans) (CarrySource.kernel c).surfaceBody s
    rw [Source.source_split,CarrySource.source_split,CarrySource.before_eq,CarrySource.after_eq,run_append,run_append]
    apply congrArg (fun f => (run (M r plans) (parts c).before s).bind f)
    funext t
    simp only [run,iter_run]
  · intro b
    change Safety.traceSafeList (M r plans) b (Source.kernel c).surfaceBody s ↔ Safety.traceSafeList (M r plans) b (CarrySource.kernel c).surfaceBody s
    rw [Source.source_split,CarrySource.source_split,CarrySource.before_eq,CarrySource.after_eq,Safety.traceSafeList_append,Safety.traceSafeList_append]
    refine and_congr Iff.rfl ?_
    apply forall_congr'
    intro t
    apply imp_congr_right
    intro _
    rw [Safety.traceSafeList_unfold,Safety.traceSafeList_unfold]
    simp only [iter_run,iter_safe]

theorem no_strong_refutation (B : Nat) (c : Config) (scale : Ext) :
    ¬ ((original B c scale).pair (candidate B c scale)).Inequivalent := by
  intro claim
  obtain ⟨r,ok,plans,vals,adm,std,bounds,s,inb,cells,xs,hxs,safe,a,ar,rest⟩:=claim
  let left:=Source.kernel c
  let right:=CarrySource.kernel c
  obtain ⟨ps,perm,eq⟩ := (serialization_launch _ _).mp hxs
  let ys:=ps.map fun p=>(right,p)
  have hy : Serialization ((candidate B c scale).launches vals) ys :=
    (serialization_launch _ _).mpr ⟨ps,perm,rfl⟩
  obtain ⟨_,b,br,o,j,active,ne⟩:=rest ys hy
  have same : runSchedule (runs xs r plans) s=runSchedule (runs ys r plans) s := by
    rw [runs_eq_runsOn,runs_eq_runsOn,eq]
    simp only [ys,runsOn,List.map_map,Function.comp_def]
    exact (schedule_congruence (fun p:LaunchProgram=>p.on left (M r plans))
      (fun p:LaunchProgram=>p.on right (M r plans))
      (fun j t=>(same_source r plans c ((j.on left (M r plans)).initial t)).1)
      (fun j t b=>(same_source r plans c ((j.on left (M r plans)).initial t)).2 b) ps s).1
  rw [ar,br] at same
  cases same
  exact ne rfl

#axiomsClean same_source
#axiomsClean no_strong_refutation
end
end VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.RoundedFP
