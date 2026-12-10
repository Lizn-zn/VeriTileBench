import bench.tritonbench_g.triton_argmax.Proofs.RoundedDimensionSafety
import bench.support.FP.Rounded.LaunchDomain
import bench.support.FP.Rounded.ScheduleCongruence
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP.Dim
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 35000
open JITNativeDimensionIO (quotient remainder coordinates)

def kernel (cand wide : Bool) : ComputeKernel := if cand then
  JITCandidate.argmax_kernel_shiftedKernel BoundSource.X BoundSource.O 128 128 wide else
  JITSource.argmax_kernel_repairedKernel BoundSource.X BoundSource.O 128 128 wide

def launch (r : Rounding) (plans : Plans) (c : DimConfig) (cand wide : Bool) (job : Nat×Nat) : Invocation Ext :=
  JITIO.dimensionLaunch (model r plans) (kernel cand wide) c.outer c.extent c.inner 0 (job.1*c.inner+job.2)

def pg (c : DimConfig) (job : Nat×Nat) : LaunchProgram :=
  let j:=JITIO.dimensionLaunch Exact.back (kernel Bool.false Bool.false) c.outer c.extent c.inner 0 (job.1*c.inner+job.2)
  programOf j j.arguments

def label (c : DimConfig) (j : LaunchProgram) : Nat×Nat :=
  (j.pids 0/c.inner,j.pids 0%c.inner)

theorem pg_inverse (c : DimConfig) (job : Nat×Nat) (member : job∈BoundSource.groups c) :
    label c (pg c job)=job := by
  have hi:=BoundSource.group_inner c job member
  change ((job.1*c.inner+job.2)/c.inner,(job.1*c.inner+job.2)%c.inner)=job
  exact Prod.ext (quotient c job hi) (remainder c job hi)

theorem serialized (r : Rounding) (plans : Plans) (c : DimConfig) (cand wide : Bool)
    (xs : List (ComputeKernel×LaunchProgram)) (hx : Serialization [dimensionLaunch (kernel cand wide) c] xs) :
    ∃ work : List (Nat×Nat),work.Perm (BoundSource.groups c) ∧ runs xs r plans=work.map (launch r plans c cand wide) := by
  have h : Serialization [⟨kernel cand wide,(BoundSource.groups c).map (pg c)⟩] xs := by
    simpa [dimensionLaunch,KernelLaunch.ofInvocations,pg,List.map_map,Function.comp_def,programOf,JITIO.dimensionLaunch,JITIO.atProgram] using hx
  obtain ⟨work,perm,eq⟩:=serialization_mapped_on (kernel cand wide) (BoundSource.groups c) (pg c) (label c) (pg_inverse c) xs h
  refine ⟨work,perm,?_⟩
  rw [runs_eq_runsOn,eq]
  simp [runsOn,List.map_map,Function.comp_def,launch,pg,programOf,LaunchProgram.on,
    JITIO.dimensionLaunch,JITIO.atProgram]

def result (r : Rounding) (plans : Plans) (c : DimConfig) (before : State Ext) (job : Nat×Nat) (lane : Fin 128) : Int :=
  Int.ofNat ((vectorLoop r plans before BoundSource.X c.outer c.extent c.inner 128 128
    (job.1*128) job.2 (by decide) 0 (fun _ => (.negInf,0)) lane).2)

theorem program (r : Rounding) (plans : Plans) (c : DimConfig) (cand wide : Bool)
    (job : Nat×Nat) (hi : job.2<c.inner) (s before : State Ext) (same : s.mem BoundSource.X=before.mem BoundSource.X) :
    ∃ t, (launch r plans c cand wide job).run s=some t ∧
      (∀ lane : Fin 128, job.1*128+lane.val<c.outer → t.mem (Region.cast BoundSource.O) ((job.1*128+lane.val)*c.inner+job.2)=.mk .int (result r plans c before job lane)) ∧
      (∀ reg off,(reg≠Region.cast BoundSource.O ∨ ∀ lane : Fin 128,
        job.1*128+lane.val<c.outer → off≠(job.1*128+lane.val)*c.inner+job.2) → t.mem reg off=s.mem reg off) := by
  let initial:=(JITIO.atProgram (model r plans) (kernel cand wide) (job.1*c.inner+job.2)).initial s
  have hp : initial.pids 0=job.1*c.inner+job.2 := by simp [initial]
  have hm : initial.mem=s.mem := Invocation.initial_mem _ _
  obtain ⟨t,ran,outputs,frame⟩:=source_reference r plans initial BoundSource.X BoundSource.O
    c.outer c.extent c.inner 128 128 0 wide (by decide) (by omega)
  have run : (launch r plans c cand wide job).run s=some t := by
    unfold launch Invocation.run
    rw [JITIO.dimensionLaunch_initial]
    change exec (model r plans) (kernel cand wide) (JITDimension.arguments initial c.outer c.extent c.inner 0)=some t
    cases cand
    · exact ran
    · exact (JITPair.Dimension.kernel_run _ _ _ _ _ _ _).symm.trans ran
  refine ⟨t,run,?_,?_⟩
  · intro lane active
    have h:=outputs lane (by simpa [hp,quotient c job hi] using active)
    simp only [hp,Nat.add_zero,quotient c job hi,remainder c job hi] at h
    rw [loop_memory r plans before initial BoundSource.X (by rw [hm,same])] at h
    exact h
  · intro reg off outside
    simpa only [hp,Nat.add_zero,quotient c job hi,remainder c job hi,hm] using
      frame reg off (by simpa only [hp,Nat.add_zero,quotient c job hi,remainder c job hi] using outside)

theorem program_safe (r : Rounding) (plans : Plans) (c : DimConfig) (cand wide : Bool)
    (job : Nat×Nat) (hi : job.2<c.inner) (s : State Ext) (bounds : RegionName → Nat)
    (input : ∀ row col inner,row<c.outer → col<c.extent → inner<c.inner → row*c.extent*c.inner+col*c.inner+inner<bounds BoundSource.X)
    (output : ∀ row inner,row<c.outer → inner<c.inner → row*c.inner+inner<bounds (Region.cast BoundSource.O)) :
    (launch r plans c cand wide job).Safe bounds s := by
  let initial:=(JITIO.atProgram (model r plans) (kernel cand wide) (job.1*c.inner+job.2)).initial s
  have hp : initial.pids 0=job.1*c.inner+job.2 := by simp [initial]
  have safe:=source_safe r plans initial BoundSource.X BoundSource.O c.outer c.extent c.inner 128 128 0 wide (by decide)
      bounds (fun row col hr hc=>by simpa only [hp,Nat.add_zero,remainder c job hi] using input row col _ hr hc hi)
      (fun lane hr=>by
        simp only [hp,Nat.add_zero,quotient c job hi,remainder c job hi] at hr ⊢
        exact output _ _ hr hi)
  unfold launch Invocation.Safe
  rw [JITIO.dimensionLaunch_initial]
  change TraceSafe (model r plans) bounds (kernel cand wide) (JITDimension.arguments initial c.outer c.extent c.inner 0)
  cases cand
  · exact safe
  · exact (JITPair.Dimension.kernel_safe _ _ _ _ _ _ _ _).mp safe

theorem grid_execution (r : Rounding) (plans : Plans) (c : DimConfig) (cand wide : Bool)
    (jobs : List (Nat × Nat)) (valid : ∀ job,job∈jobs → job.2<c.inner)
    (s before : State Ext) (same : s.mem BoundSource.X=before.mem BoundSource.X) :
    ∃ t, runSchedule (jobs.map (launch r plans c cand wide)) s=some t ∧
      (∀ row inner,row<c.outer → inner<c.inner → t.mem (Region.cast BoundSource.O) (row*c.inner+inner)=
          if (row/128,inner)∈jobs then .mk .int (result r plans c before (row/128,inner) ⟨row%128,by omega⟩)
          else s.mem (Region.cast BoundSource.O) (row*c.inner+inner)) ∧
      (∀ reg off,(reg≠Region.cast BoundSource.O ∨ ∀ row inner,row<c.outer → inner<c.inner → off≠row*c.inner+inner) → t.mem reg off=s.mem reg off) := by
  induction jobs generalizing s with
  | nil=>exact ⟨s,rfl,by simp,by simp⟩
  | cons job jobs ih=>
    have hi:=valid job (by simp)
    obtain ⟨a,ran,out,frame⟩:=program r plans c cand wide job hi s before same
    have next : a.mem BoundSource.X=before.mem BoundSource.X := by
      funext off
      rw [frame _ _ (Or.inl (by decide)),same]
    obtain ⟨t,runs,outputs,frames⟩:=ih (fun j hj=>valid j (by simp [hj])) a next
    refine ⟨t,?_,?_,?_⟩
    · simp only [List.map_cons,runSchedule,ran,Option.bind_some]
      exact runs
    · intro row inner hr hk
      rw [outputs row inner hr hk]
      by_cases later : (row/128,inner)∈jobs
      · simp [later]
      · simp only [if_neg later,List.mem_cons]
        by_cases owner : (row/128,inner)=job
        · simp only [owner,true_or,if_true]
          have ownerRow : row/128=job.1:=congrArg Prod.fst owner
          have ownerInner : inner=job.2:=congrArg Prod.snd owner
          have rowEq : job.1*128+row%128=row := by rw [←ownerRow];omega
          have stored:=out ⟨row%128,by omega⟩ (by simpa [rowEq] using hr)
          simpa only [Fin.val_mk,rowEq,←ownerInner] using stored
        · simp only [owner,later,false_or,if_false]
          apply frame
          right
          intro lane _ equal
          obtain ⟨sameRow,sameInner⟩:=coordinates c.inner row (job.1*128+lane.val) inner job.2 hk hi equal
          have rowDiv : (job.1*128+lane.val)/128=job.1:=by omega
          apply owner
          exact Prod.ext (by rw [sameRow,rowDiv]) sameInner
    · intro reg off outside
      rw [frames reg off outside]
      apply frame
      rcases outside with region|miss
      · exact Or.inl region
      · exact Or.inr (fun lane hr=>miss (job.1*128+lane.val) job.2 hr hi)

theorem schedule_safe (r : Rounding) (plans : Plans) (c : DimConfig) (cand wide : Bool)
    (jobs : List (Nat×Nat)) (valid : ∀ job,job∈jobs → job.2<c.inner) (s : State Ext) (bounds : RegionName → Nat)
    (input : ∀ row col inner,row<c.outer → col<c.extent → inner<c.inner → row*c.extent*c.inner+col*c.inner+inner<bounds BoundSource.X)
    (output : ∀ row inner,row<c.outer → inner<c.inner → row*c.inner+inner<bounds (Region.cast BoundSource.O)) :
    ScheduleSafe bounds (jobs.map (launch r plans c cand wide)) s := by
  induction jobs generalizing s with
  | nil=>trivial
  | cons job rest ih=>exact ⟨program_safe r plans c cand wide job (valid job (by simp)) s bounds input output,
    fun t _=>ih (fun j hj=>valid j (by simp [hj])) t⟩

#axiomsClean serialized
#axiomsClean program
#axiomsClean program_safe
#axiomsClean grid_execution
#axiomsClean schedule_safe
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP.Dim
