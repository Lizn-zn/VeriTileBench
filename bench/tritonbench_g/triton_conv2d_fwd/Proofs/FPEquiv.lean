import bench.tritonbench_g.triton_conv2d_fwd.Proofs.RoundedBackend
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.Conv2d.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelBinding
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 32000

private def prog (pid : Program) : LaunchProgram :=
  { pids := fun k=>if k=0 then pid.1 else if k=1 then pid.2.1 else if k=2 then pid.2.2 else 0 }
private theorem serialized (s : Shape) (k : ComputeKernel) (order : List (ComputeKernel×LaunchProgram))
    (h : Serialization [launch k s] order) :
    ∃ ids : List Program, ids.Perm (programs s) ∧ order=ids.map (fun i=>(k,prog i)) :=
  serialization_mapped k (programs s) prog (fun g=>(g.pids 0,g.pids 1,g.pids 2))
    (fun i=>by rcases i with ⟨a,b,c⟩; rfl) order h
private def oldJob (M : Algebra Ext) (s : Shape) (f : Flags) (pid : Program) : Invocation Ext :=
  (prog pid).on (Pair.originalKernel s f) (KernelGrid.backend M (halfDot M) (defaultDot M) f)

private theorem old_run (M : Algebra Ext) (s : Shape) (f : Flags) (ps : List Program) (t : State Ext) :
    runSchedule (ps.map (oldJob M s f)) t = KernelGrid.run M (halfDot M) (defaultDot M) s f ps t := by
  induction ps generalizing t with
  | nil => rfl
  | cons i ps ih =>
    change ((oldJob M s f i).run t).bind (runSchedule (ps.map (oldJob M s f))) =
      (KernelGrid.program M (halfDot M) (defaultDot M) s f i t).bind (KernelGrid.run M (halfDot M) (defaultDot M) s f ps)
    have eq : (oldJob M s f i).run t = KernelGrid.program M (halfDot M) (defaultDot M) s f i t := rfl
    rw [eq]; cases KernelGrid.program M (halfDot M) (defaultDot M) s f i t <;> simp [ih]

private theorem old_safe (M : Algebra Ext) (s : Shape) (v : Valid s) (f : Flags)
    (bounds : RegionName→Nat)
    (hIn : ∀ r o, ConvIO.Occurs s r o → o<bounds r)
    (hOut : ∀ x,s.Active x → outputPointer s x<bounds "output")
    (ps : List Program) (hg : ∀ q∈ps,q.2.2<s.groups) (t : State Ext) :
    ScheduleSafe bounds (ps.map (oldJob M s f)) t := by
  induction ps generalizing t with
  | nil => trivial
  | cons pid rest ih =>
    refine ⟨?_,fun u _=>ih (fun q h=>hg q (by simp [h])) u⟩
    have group := hg pid (by simp)
    have h : KernelHalf.Access.Bounds (parameters s f) (atProgram pid t) bounds := by
      constructor
      · intro hh ha ww hb cc hc i active
        exact hIn _ _ (ConvIO.source_input_occurs s v f pid group t hh ww cc i active)
      · intro hh ha ww hb cc hc i active
        exact hIn _ _ (ConvIO.source_weight_occurs s v f pid group t hh ww cc ha hb i active)
      · intro i active
        have h := hOut (cell pid i) ((active_iff s v f pid group t i).mp active)
        simpa only [output_address s v f] using h
    change TraceSafe (KernelGrid.backend M (halfDot M) (defaultDot M) f) bounds
      (KernelSource.kernel f.fp16 (parameters s f)) (atProgram pid t)
    cases hf : f.fp16
    · have h' : KernelDefault.Access.Bounds (parameters s f) (atProgram pid t) bounds := ⟨h.input,h.weight,h.output⟩
      simpa [KernelGrid.backend,KernelSource.kernel,hf] using KernelDefault.Access.source_safe M (defaultDot M) _ _ bounds h'
    · simpa [KernelGrid.backend,KernelSource.kernel,hf] using KernelHalf.Access.source_safe M (halfDot M) _ _ bounds h

private theorem job_run (M : Algebra Ext) (good : Good M) (s : Shape) (f : Flags) (pid : Program) (t : State Ext) :
    (oldJob M s f pid).run t = ((prog pid).on (Pair.originalKernel s f) M).run t :=
  (whole M good (parameters s f) f (atProgram pid t)).1
private theorem job_safe (M : Algebra Ext) (good : Good M) (s : Shape) (f : Flags) (pid : Program) (t : State Ext) (b : RegionName→Nat) :
    (oldJob M s f pid).Safe b t ↔ ((prog pid).on (Pair.originalKernel s f) M).Safe b t :=
  (whole M good (parameters s f) f (atProgram pid t)).2 b
private theorem cand_run (M : Algebra Ext) (good : Good M) (s : Shape) (f : Flags) (pid : Program) (t : State Ext) :
    (oldJob M s f pid).run t = ((prog pid).on (Pair.kernel s f) M).run t :=
  (job_run M good s f pid t).trans (Pair.kernel_run M s f (atProgram pid t))
private theorem cand_safe (M : Algebra Ext) (good : Good M) (s : Shape) (f : Flags) (pid : Program) (t : State Ext) (b : RegionName→Nat) :
    (oldJob M s f pid).Safe b t ↔ ((prog pid).on (Pair.kernel s f) M).Safe b t :=
  (job_safe M good s f pid t b).trans (Pair.kernel_safe M b s f (atProgram pid t))

specification equivalence (s : Shape) (f : Flags) (R : Rules) : original s f ≡[R] candidate s f := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original s f) (candidate s f) rfl Good good_rounded
  intro M good allowed xs ys hxs hys vals dom bounds inb initial cells
  have valid : Valid s := dom.1
  obtain ⟨l,lp,le⟩ := serialized s (Pair.originalKernel s f) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized s (Pair.kernel s f) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (fun id=>(prog id).on (Pair.originalKernel s f) M) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def]
  have rs : runsOn (ys vals) M=r.map (fun id=>(prog id).on (Pair.kernel s f) M) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def]
  have group (ps : List Program) (perm : ps.Perm (programs s)) : ∀ pid∈ps,pid.2.2<s.groups := by
    intro pid hp
    have h := perm.mem_iff.mp hp
    rcases pid with ⟨a,b,g⟩
    simp only [programs,List.mem_product,List.mem_range] at h
    exact h.2.2
  have sin : ∀ reg o, ConvIO.Occurs s reg o → o<bounds reg := by
    intro reg o h
    obtain ⟨pos,hr,ha⟩ := h
    have h := inb.2.1 pos.1 pos.2 trivial
    change ConvIO.readAddress s pos.1 pos.2 < bounds (ConvIO.inputChannels s)[pos.1].buf at h
    simpa only [hr,ha] using h
  have sout : ∀ x,s.Active x → outputPointer s x<bounds "output" := by
    intro x hx
    exact inb.2.2.1 (0 : Fin 1) (⟨x.group,hx.1⟩,⟨x.spatial,hx.2.1⟩,⟨x.feature,hx.2.2⟩,()) trivial
  have safe (ps : List Program) (perm : ps.Perm (programs s)) :=
    old_safe M s valid f bounds sin sout ps (group ps perm) initial
  have conA := schedule_congruence (oldJob M s f) (fun id=>(prog id).on (Pair.originalKernel s f) M)
    (job_run M good s f) (job_safe M good s f) l initial
  have conB := schedule_congruence (oldJob M s f) (fun id=>(prog id).on (Pair.kernel s f) M)
    (cand_run M good s f) (cand_safe M good s f) r initial
  obtain ⟨a,ha,_,va,fa⟩ := KernelGrid.run_correct M (halfDot M) (defaultDot M) s valid f l (group l lp) initial
  obtain ⟨b,hb,_,vb,fb⟩ := KernelGrid.run_correct M (halfDot M) (defaultDot M) s valid f r (group r rp) initial
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact (conA.2 bounds).mp (safe l lp)
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [rs]; exact (conB.2 bounds).mp (safe r rp)
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [ls]; exact conA.1.symm.trans ((old_run M s f l initial).trans ha)
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [rs]; exact conB.1.symm.trans ((old_run M s f r initial).trans hb)
  · intro o j active
    have oz : o=(0 : Fin 1) := Fin.eq_zero o
    subst o
    let x := ConvIO.outputCell s j
    have hx : s.Active x := ConvIO.active_output s j
    have ma := va x hx
    have mb := vb x hx
    rw [if_pos (lp.mem_iff.mpr (KernelGrid.owner_mem s valid x hx))] at ma
    rw [if_pos (rp.mem_iff.mpr (KernelGrid.owner_mem s valid x hx))] at mb
    change mapCell id (a.mem "output" (outputPointer s x))=mapCell id (b.mem "output" (outputPointer s x))
    rw [ma,mb]
  · intro reg o outside
    apply fa
    by_cases he : reg≠"output"
    · exact Or.inl he
    · right
      by_contra hn
      obtain ⟨j,hj⟩ := ConvIO.output_covers s valid o (by omega)
      have miss := outside.1 (0 : Fin 1) j trivial
      exact (miss.resolve_left he) hj.symm
  · intro reg o outside
    apply fb
    by_cases he : reg≠"output"
    · exact Or.inl he
    · right
      by_contra hn
      obtain ⟨j,hj⟩ := ConvIO.output_covers s valid o (by omega)
      have miss := outside.1 (0 : Fin 1) j trivial
      exact (miss.resolve_left he) hj.symm

private def witnessShape : Shape := ⟨1,1,1,1,1,1,1,1,1,0,0,1,1,1,1,1,1,1,1,1,1,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessShape).Inputs,
      IO.FP.admissible witnessShape vals ∧ StandardInputs (IO.FP.io witnessShape) vals ∧
      ∃ bounds s, (IO.FP.io witnessShape).InBounds bounds vals ∧ (IO.FP.io witnessShape).InputCells vals s := by
  let io := IO.FP.io witnessShape
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _=>FP.Structural.Cell.mk .fp32 (.fin 0)
      regs := fun _ _ _=>none
      pids := fun _=>0
      numPids := fun _=>1
      undef := fun d _ _=>defaultValue d }
  let bounds (reg : RegionName) := if reg∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · constructor <;> decide
  · intro i j active; change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun reg h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 2 at i; fin_cases i
      all_goals change Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit at j
      all_goals have h : j=(0,0,0,0,()) := Subsingleton.elim _ _
      all_goals subst j; decide
    · intro i j active; have hi : i=(0 : Fin 1) := Fin.eq_zero i; subst i
      change Fin 1 × Fin 1 × Fin 1 × PUnit at j
      have h : j=(0,0,0,()) := Subsingleton.elim _ _
      subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.Conv2d.RoundedFP
