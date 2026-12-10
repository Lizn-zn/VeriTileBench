import bench.tritonbench_g.max_reduction.Proofs.RoundedIndexPair
import bench.tritonbench_g.max_reduction.Proofs.RoundedMaskPair
import bench.tritonbench_g.max_reduction.Proofs.RoundedScalarExecution
import bench.tritonbench_g.max_reduction.Proofs.RoundedDimensionExecution
import bench.tritonbench_g.max_reduction.Proofs.RoundedSafety
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.MaxReduction.RoundedFP
open VeriTile Triton FP.Structural RoundedExt PublicIO
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 24000

/-- Both scalar source versions have the same real final state, and perform
only their single public store. -/
theorem stage_complete (A : Algebra Ext) (second : Bool) (inp out : RegionName)
    (N B : Nat) (s : State Ext) (hB : 0<B) :
    ∃ t value, (∀ cand : Bool, FP.Structural.exec A (stageSource second cand inp out N B) s=some t) ∧
      t.mem=(s.write out (stageOutput second (s.pids 0)) (.mk .real value)).mem := by
  cases second
  · obtain ⟨t,v,ran,mem⟩:=stage1_exec A inp out N B s hB
    refine ⟨t,v,?_,mem⟩
    intro cand
    cases cand
    · exact ran
    · exact (stage1_same_run A inp out N B s).symm.trans ran
  · obtain ⟨t,v,ran,mem⟩:=stage2_exec A inp out N B s hB
    refine ⟨t,v,?_,mem⟩
    intro cand
    cases cand
    · exact ran
    · exact (stage2_same_run A inp out N B s).symm.trans ran

def prog (p k : Nat) : LaunchProgram := {pids := fun ax=>if ax=0 then p else if ax=1 then k else 0}

def scalarProg (pid : Nat) : LaunchProgram := {pids:=axis0 pid}

theorem scalar_complete (r : Rounding) (plans : Plans) (second : Bool)
    (inp out : RegionName) (N B pid : Nat) (positive : 0<B)
    (vals : (windows (stageIO engine second inp out N B pid)).Inputs)
    (b : RegionBounds) (hb : (windows (stageIO engine second inp out N B pid)).InBounds b vals) (s : State Ext) :
    ∃ t,
      (∀ cand : Bool, runSchedule (runsOn [(stageSource second cand inp out N B,scalarProg pid)] (RoundedKernelPair.backend r plans)) s=some t) ∧
      (∀ cand : Bool, ScheduleSafe b (runsOn [(stageSource second cand inp out N B,scalarProg pid)] (RoundedKernelPair.backend r plans)) s) ∧
      (windows (stageIO engine second inp out N B pid)).Frame vals s t := by
  let A := RoundedKernelPair.backend r plans
  let i := ((scalarProg pid).on (stageSource second Bool.false inp out N B) A).initial s
  have hp : i.pids 0=pid := by simp [i,prog,scalarProg,axis0,LaunchProgram.on,Invocation.initial,bindRegisters]
  obtain ⟨t,v,ran,mem⟩:=stage_complete A second inp out N B i positive
  refine ⟨t,?_,?_,?_⟩
  · intro cand
    change (FP.Structural.exec A (stageSource second cand inp out N B) i).bind some=some t
    rw [ran cand];rfl
  · intro cand
    refine ⟨?_,fun _ _=>trivial⟩
    apply stage_safe A second cand inp out N B positive i b
    · intro j hj
      exact hb.2.1 (0:Fin 1) (j,()) (by simpa [hp] using hj)
    · rw [hp]
      exact hb.2.2.1 (0:Fin 1) () trivial
  · intro rg off outside
    rw [mem,hp]
    exact State.write_other i out rg (stageOutput second pid) off _ (outside.1 (0:Fin 1) () trivial)

theorem dim_complete (r : Rounding) (plans : Plans) (inp ov oi : RegionName)
    (M N K BM BN p k : Nat) (positive : 0<BN)
    (vals : (windows (dimensionIO engine id id inp ov oi M N K BM BN p k)).Inputs)
    (b : RegionBounds)
    (hb : (windows (dimensionIO engine id id inp ov oi M N K BM BN p k)).InBounds b vals)
    (s : State Ext) :
    ∃ t,
      (∀ cand : Bool, runSchedule (runsOn [((if cand then max_dimension_commutedKernel inp ov oi M N K BM BN
          else MaxReduction.max_kernel inp ov oi M N K BM BN),prog p k)] (RoundedKernelPair.backend r plans)) s=some t) ∧
      (∀ cand : Bool, ScheduleSafe b (runsOn [((if cand then max_dimension_commutedKernel inp ov oi M N K BM BN
          else MaxReduction.max_kernel inp ov oi M N K BM BN),prog p k)] (RoundedKernelPair.backend r plans)) s) ∧
      (windows (dimensionIO engine id id inp ov oi M N K BM BN p k)).Frame vals s t := by
  let A := RoundedKernelPair.backend r plans
  let i := ((prog p k).on (MaxReduction.max_kernel inp ov oi M N K BM BN) A).initial s
  have hp : i.pids 0=p := by simp [i,prog,scalarProg,axis0,LaunchProgram.on,Invocation.initial,bindRegisters]
  have hk : i.pids 1=k := by simp [i,prog,scalarProg,axis0,LaunchProgram.on,Invocation.initial,bindRegisters]
  obtain ⟨t,v,idx,ran,mem⟩:=dimension_exec r plans inp ov oi M N K BM BN i positive
  have eq := dimension_same_run A inp ov oi M N K BM BN i
  refine ⟨t,?_,?_,?_⟩
  · intro cand
    change (FP.Structural.exec A (if cand then max_dimension_commutedKernel inp ov oi M N K BM BN
          else MaxReduction.max_kernel inp ov oi M N K BM BN) i).bind some=some t
    cases cand
    · change (FP.Structural.exec A (MaxReduction.max_kernel inp ov oi M N K BM BN) i).bind some=some t
      have rr : FP.Structural.exec A (MaxReduction.max_kernel inp ov oi M N K BM BN) i=some t := ran
      rw [rr];rfl
    · change (FP.Structural.exec A (max_dimension_commutedKernel inp ov oi M N K BM BN) i).bind some=some t
      rw [←eq]
      have rr : FP.Structural.exec A (MaxReduction.max_kernel inp ov oi M N K BM BN) i=some t := ran
      rw [rr];rfl
  · intro cand
    refine ⟨?_,fun _ _=>trivial⟩
    apply dimension_safe r plans cand inp ov oi M N K BM BN positive i b
    · intro a j hm hn
      rw [hp,hk]
      exact hb.2.1 (0:Fin 1) (a,j,()) ⟨by simpa [hp] using hm,hn⟩
    · intro j hm
      rw [hp,hk]
      exact hb.2.2.1 (0:Fin 2) (j,()) (by simpa [hp] using hm)
    · intro j hm
      rw [hp,hk]
      exact hb.2.2.1 (1:Fin 2) (j,()) (by simpa [hp] using hm)
  · intro rg off outside
    rw [mem]
    apply stores_frame
    · by_cases h : rg=ov
      · right
        intro j act
        rw [hp,hk]
        exact (outside.1 (0:Fin 2) j (by simpa [hp] using act)).resolve_left (not_not_intro h)
      · exact Or.inl h
    · by_cases h : rg=oi
      · right
        intro j act
        rw [hp,hk]
        exact (outside.1 (1:Fin 2) j (by simpa [hp] using act)).resolve_left (not_not_intro h)
      · exact Or.inl h

theorem complete_equivalence (stage : Stage) (inp ov oi : RegionName) (M N K BM BN p k : Nat) (R : Rules) :
    original stage inp ov oi M N K BM BN p k ≡[R] candidate stage inp ov oi M N K BM BN p k := by
  apply RoundedKernelPair.of_equivalent R (p:=original stage inp ov oi M N K BM BN p k) (q:=candidate stage inp ov oi M N K BM BN p k) rfl
  intro r ok plans vals adm std b hb s cells xs hx ys hy
  cases stage
  · have ex : xs=[(stageSource Bool.false Bool.false inp ov N BN,scalarProg p)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
    have ey : ys=[(stageSource Bool.false Bool.true inp ov N BN,scalarProg p)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
    obtain ⟨t,ran,safe,frame⟩:=scalar_complete r plans Bool.false inp ov N BN p adm vals b hb s
    rw [ex,ey, runs_eq_runsOn, runs_eq_runsOn]
    exact ⟨safe Bool.false,safe Bool.true,t,t,ran Bool.false,ran Bool.true,fun _ _ _=>rfl,frame,frame⟩
  · have ex : xs=[(stageSource Bool.true Bool.false inp ov N BN,scalarProg p)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
    have ey : ys=[(stageSource Bool.true Bool.true inp ov N BN,scalarProg p)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
    obtain ⟨t,ran,safe,frame⟩:=scalar_complete r plans Bool.true inp ov N BN p adm vals b hb s
    rw [ex,ey, runs_eq_runsOn, runs_eq_runsOn]
    exact ⟨safe Bool.false,safe Bool.true,t,t,ran Bool.false,ran Bool.true,fun _ _ _=>rfl,frame,frame⟩
  · have ex : xs=[(MaxReduction.max_kernel inp ov oi M N K BM BN,prog p k)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hx
    have ey : ys=[(max_dimension_commutedKernel inp ov oi M N K BM BN,prog p k)] := (RoundedKernelPair.serialization_one_program _ _ _).mp hy
    obtain ⟨t,ran,safe,frame⟩:=dim_complete r plans inp ov oi M N K BM BN p k adm vals b hb s
    rw [ex,ey, runs_eq_runsOn, runs_eq_runsOn]
    exact ⟨safe Bool.false,safe Bool.true,t,t,ran Bool.false,ran Bool.true,fun _ _ _=>rfl,frame,frame⟩
#axiomsClean complete_equivalence
#axiomsClean scalar_complete
#axiomsClean dim_complete
end
end VeriTile.Bench.Repairs.MaxReduction.RoundedFP
