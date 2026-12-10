import bench.tritonbench_g.attention_kernel.Proofs.RoundedSafetyParts
import bench.tritonbench_g.attention_kernel.Proofs.RoundedOutputGrid
import bench.support.FP.KernelReplay
namespace VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole001 Source Whole Machine Whole002
open FP.Structural.Safety IOSafety
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false

private abbrev old (r : Rounding) (plans : Plans) := engine (withDot (adapted r plans) (actualDot r plans))

private theorem list_run (A B : Algebra Ext) (code : List ComputeStmt)
    (steps : ∀ i : Fin code.length,∀ s,step A code[i] s=step B code[i] s) :
    ∀ s,run A code s=run B code s := by
  have h : ∀ st∈code,∀ s,step A st s=step B st s := by
    intro st hs s
    obtain ⟨i,hi,rfl⟩:=List.getElem_of_mem hs
    exact steps ⟨i,hi⟩ s
  clear steps
  induction code with
  | nil=>intro s; simp [run]
  | cons st rest ih=>
    intro s
    simp only [run,h st (List.mem_cons_self) s]
    cases hs : step B st s
    · rfl
    · exact ih (fun x hx=>h x (List.mem_cons_of_mem _ hx)) _

private theorem prefix_match (r : Rounding) (slots : CastSlots r) (plans : Plans) (p : Parameters) :
    ∀ s,run (model r plans) (Source.parts p).before s=run (old r plans) (Source.parts p).before s :=
  list_run _ _ _ (fun i t=>before_steps r slots plans p t i)

private theorem loop_match (r : Rounding) (plans : Plans) (p : Parameters) :
    BackendCongruent (model r plans) (old r plans) [Source.sourceLoop p] := by
  unfold Source.sourceLoop
  apply dynamic_range_backend_congruence
  · exact list_backend_congruence_of_steps _ _ _ (fun i t=>body_steps r plans p t i)
      (fun i t b=>original_safe_steps r plans p t b i)
  · intro t; simp [evalOp_unfold]
  · intro b t; simp [Safety.safeOp_unfold]

theorem source_safe_with_slots (r : Rounding) (slots : CastSlots r) (plans : Plans) (p : Parameters)
    (s : State Ext) (guard : Guard p) (bounds : RegionName→Nat) (hb : Bounds p s bounds) :
    TraceSafe (model r plans) bounds (Source.kernel p) s := by
  inline_lets =>
    let M:=adapted r plans
    let D:=actualDot r plans
    let ent:=Source.entry M D p s
    obtain ⟨mid,ran,row,ctx⟩:=loopExec M D p s ent.val guard.bn (entry_context M D p s)
    have hlo : ent.val.regs .nat [] "lo"=some (fun _=>0) := (entry_bounds M D p s).1
    have hhi : ent.val.regs .nat [] "hi"=some (fun _=>p.length) := (entry_bounds M D p s).2
    have oldRan : step (old r plans) (sourceLoop p) ent.val=some mid := by
      simpa [sourceLoop,step,evalOp_unfold,hlo,hhi,old,M,D] using ran
    have oldSafe : stepSafe (old r plans) bounds (sourceLoop p) ent.val := by
      change stepSafe (engine (withDot M D)) bounds (sourceLoop p) ent.val
      simp only [sourceLoop,stepSafe_unfold,safeOp_unfold]
      simp only [evalOp_unfold,hlo,hhi]
      exact ⟨trivial,trivial,trivial,range_safe M D p s ent.val 0 _
        (entry_context M D p s) guard bounds hb⟩
    have runEq : step (model r plans) (sourceLoop p) ent.val = step (old r plans) (sourceLoop p) ent.val := by
      simpa [run] using (loop_match r plans p ent.val).1
    have safeEq : stepSafe (model r plans) bounds (sourceLoop p) ent.val ↔ stepSafe (old r plans) bounds (sourceLoop p) ent.val := by
      simpa [traceSafeList_cons,traceSafeList_nil] using (loop_match r plans p ent.val).2 bounds
    change traceSafeList _ _ (Source.kernel p).surfaceBody _
    rw [Source.source_body,List.append_assoc,traceSafeList_append]
    refine ⟨actual_entry_safe (model r plans) p s bounds hb,?_⟩
    intro t ht
    rw [prefix_match r slots plans p] at ht
    have eq:=Option.some.inj (ht.symm.trans ent.property)
    subst t
    change traceSafeList _ _ (sourceLoop p::(parts p).after) _
    exact traceSafeList_cons_of_step (safeEq.mpr oldSafe) (runEq.trans oldRan)
      (actual_post_safe (model r plans) M p s mid row _ ctx bounds hb)

private def prg (p : Parameters) (pid : Whole.Program) : LaunchProgram :=
  {clearRegisters:=Bool.true,pids:=ids pid,numPids:=some (dimensions (grid p))}
private def inv (M : Algebra Ext) (k : ComputeKernel) (p : Parameters) (pid : Whole.Program) : Invocation Ext :=
  (prg p pid).on k M
private theorem serial (p : Parameters) (k : ComputeKernel) (xs : List (ComputeKernel×LaunchProgram))
    (hx : Serialization [launch k p] xs) :
    ∃ work : List Whole.Program,work.Perm (programs (grid p)) ∧ xs=work.map (fun pid=>(k,prg p pid)) := by
  exact serialization_mapped k (programs (grid p)) (prg p) (fun g => (g.pids 0,g.pids 1,g.pids 2))
    (fun pid => by rcases pid with ⟨a,b,c⟩;rfl) xs hx
private theorem grid_safe (r : Rounding) (slots : CastSlots r) (plans : Plans) (p : Parameters)
    (bases : Bases) (domain : Domain p bases) (hbm : 0<p.bm) (work : List Whole.Program)
    (members : ∀ a∈work,a∈programs (grid p)) (vals : (IO.FP.io p).Inputs)
    (bounds : RegionName→Nat) (bounded : (IO.FP.io p).InBounds bounds vals) (s : State Ext) :
    ScheduleSafe bounds (work.map (inv (model r plans) (Source.kernel p) p)) s := by
  have bound (a : Whole.Program) (ha : a∈programs (grid p)) (s : State Ext):=
    IOGridSafety.bounds (adapted r plans) (actualDot r plans) p work id (fun _=>id)
      vals bounds bounded a ha s
  clear bounded vals
  induction work generalizing s with
  | nil=>trivial
  | cons a rest ih=>
    have member:=members a (by simp)
    have live : Live p := by
      by_contra empty
      rw [RawKernel.no_grid p hbm empty] at member
      exact List.not_mem_nil member
    refine ⟨?_,fun t _=>ih (fun pid hp=>members pid (by simp [hp])) t⟩
    change TraceSafe (model r plans) bounds (Source.kernel p) (start (grid p) a s)
    exact source_safe_with_slots r slots plans p _ (domain.launch live) bounds (bound a member s)

private theorem peer_safe (M : Algebra Ext) (p : Parameters) (work : List Whole.Program) (s : State Ext)
    (bounds : RegionName→Nat) :
    ScheduleSafe bounds (work.map (inv M (Source.kernel p) p)) s ↔
      ScheduleSafe bounds (work.map (inv M (Pair.kernel p) p)) s :=
  (schedule_congruence (inv M (Source.kernel p) p) (inv M (Pair.kernel p) p)
    (fun pid t=>(Pair.kernel_run M p (start (grid p) pid t)).symm)
    (fun pid t b=>(Pair.kernel_safe M p b (start (grid p) pid t)).symm) work s).2 bounds

/-- Complete independent full-grid equivalence under an explicit sufficient
narrow-slot agreement, without modifying the actual public problem. -/
theorem conditional_equivalent (p : Parameters) :
    ((original p).pair (candidate p)).EquivalentFor (fun r=>AdmitsTable r ∧ CastSlots r) := by
  intro r ok plans vals adm std bounds inb s cells xs hxs ys hys
  have outputs:=conditional_outputs p r ok.2 plans vals adm s xs ys hxs hys
  obtain ⟨⟨bases,dom⟩,hbm,sep⟩:=adm
  obtain ⟨a,ap,ae⟩:=serial p (Source.kernel p) xs hxs
  obtain ⟨b,bp,be⟩:=serial p (Pair.kernel p) ys hys
  constructor
  · have e : runs xs r plans=a.map (inv (model r plans) (Source.kernel p) p) := by
      rw [runs_eq_runsOn,ae]; simp [runsOn,List.map_map,Function.comp_def,inv]
    rw [e]
    exact grid_safe r ok.2 plans p bases dom hbm a (fun pid h=>ap.subset h) vals bounds inb s
  constructor
  · have e : runs ys r plans=b.map (inv (model r plans) (Pair.kernel p) p) := by
      rw [runs_eq_runsOn,be]; simp [runsOn,List.map_map,Function.comp_def,inv]
    rw [e]
    apply (peer_safe (model r plans) p b s bounds).mp
    exact grid_safe r ok.2 plans p bases dom hbm b (fun pid h=>bp.subset h) vals bounds inb s
  exact outputs

#axiomsClean source_safe_with_slots
#axiomsClean conditional_equivalent
end
end VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
