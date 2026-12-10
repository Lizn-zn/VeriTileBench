import bench.tritonbench_g.rope_backward_transform.Proofs.RoundedRows

namespace VeriTile.Bench.Repairs.RopeBackwardTransform.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 32000

private def prog (row : Nat) : LaunchProgram := {pids:=axis0 row}
private theorem serialized (r : Request) (k : ComputeKernel) (seq : List (ComputeKernel×LaunchProgram))
    (h : Serialization (launches k r) seq) :
    ∃ ids : List Nat, ids.Perm (KernelContract.launchRows r) ∧ seq=ids.map (fun i=>(k,prog i)) :=
  serialization_mapped k (KernelContract.launchRows r) prog (fun p=>p.pids 0) (fun i=>rfl) seq h
private def originalJob (M : Algebra Ext) (r : Request) (row : Nat) : Invocation Ext :=
  (prog row).on (Source.kernel .fp32 .fp32 (parameters r)) M

private theorem schedule_run (M : Algebra Ext) (r : Request) (rows : List Nat) (s : State Ext) :
    ∃ final,runSchedule (rows.reverse.map (originalJob M r)) s=some final ∧
      final.mem=grid M r s.mem rows := by
  induction rows generalizing s with
  | nil => exact ⟨s,rfl,rfl⟩
  | cons row rows ih =>
    obtain ⟨previous,ran,mem⟩ := ih s
    let init := (originalJob M r row).initial previous
    let final := (Source.execution M (parameters r) init).val
    have ranLast : (originalJob M r row).run previous=some final :=
      (Source.execution M (parameters r) init).property
    refine ⟨final,?_,?_⟩
    · rw [List.reverse_cons,List.map_append,runSchedule_append,ran]
      simpa only [List.map_singleton,Option.bind_some,runSchedule_singleton] using ranLast
    · change (Source.execution M (parameters r) init).val.mem=_
      rw [Source.execution_memory]
      have eq : Source.referenceMemory M .fp32 .fp32 (parameters r) init = rowMemory M r row previous.mem := rfl
      rw [eq,mem]
      rfl

private theorem grid_safe (M : Algebra Ext) (r : Request) (ids : List Nat)
    (legal : ∀ row∈ids,row∈KernelContract.launchRows r)
    (bounds : RegionName→Nat) (s : State Ext)
    (data : ∀ key row h c,row<r.rows → h<r.heads key → c<r.dimension → r.offset key row h c<bounds (region key))
    (coeff : KernelContract.launched r → ∀ sine row lane,row<r.sequence → lane<r.half →
      row*r.rowStride sine+lane*r.colStride sine<bounds (if sine then "S" else "C")) :
    ScheduleSafe bounds (ids.map (originalJob M r)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons row rows ih =>
    refine ⟨?_,fun t _=>ih (fun q h=>legal q (by simp [h])) t⟩
    obtain ⟨hr,on⟩ := PublicIO.launch_member r row (legal row (by simp))
    apply SourceSafety.source_safe
    · intro sine j hj
      exact coeff on sine _ _ (Nat.mod_lt _ (PublicIO.sequence_positive r hr)) hj
    · intro key side i hi
      obtain ⟨hh,hj⟩ := (active_iff _ _ i).mp hi
      change address r row key side i<bounds (region key)
      rw [address,address_coordinate]
      exact data key row i.1.val _ hr hh (half_column r side _ hj)

specification equivalence (r : Request) (R : Rules) : original r ≡[R] candidate r := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original r) (candidate r) rfl
  intro M allowed xs ys hxs hys vals dom bounds inb initial cells
  obtain ⟨l,lp,le⟩ := serialized r (Source.kernel .fp32 .fp32 (parameters r)) (xs vals) (hxs vals)
  obtain ⟨u,up,ue⟩ := serialized r (IndexCSE.candidate (parameters r)) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (originalJob M r) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,originalJob]
  have us : runsOn (ys vals) M=u.map (fun i=>(prog i).on (IndexCSE.candidate (parameters r)) M) := by
    rw [ue]; simp [runsOn,List.map_map,Function.comp_def]
  have data : ∀ key row h c,row<r.rows → h<r.heads key → c<r.dimension → r.offset key row h c<bounds (region key) := by
    intro key row h c hr hh hc
    cases key
    · exact inb.2.1 (0 : Fin 4) (⟨row,hr⟩,⟨h,hh⟩,⟨c,hc⟩,()) trivial
    · exact inb.2.1 (1 : Fin 4) (⟨row,hr⟩,⟨h,hh⟩,⟨c,hc⟩,()) trivial
  have coeff : KernelContract.launched r → ∀ sine row lane,row<r.sequence → lane<r.half →
      row*r.rowStride sine+lane*r.colStride sine<bounds (if sine then "S" else "C") := by
    intro on sine row lane hr hl
    cases sine
    · exact inb.2.1 (2 : Fin 4) (⟨row,hr⟩,⟨lane,hl⟩,()) on
    · exact inb.2.1 (3 : Fin 4) (⟨row,hr⟩,⟨lane,hl⟩,()) on
  have safe (ids : List Nat) (p : ids.Perm (KernelContract.launchRows r)) := grid_safe M r ids
    (fun row h=>p.mem_iff.mp h) bounds initial data coeff
  have con := schedule_congruence (originalJob M r) (fun i=>(prog i).on (IndexCSE.candidate (parameters r)) M)
    (fun i s=>IndexCSE.execution M (parameters r) ((originalJob M r i).initial s))
    (fun i s bounds=>IndexCSE.trace_safe M (parameters r) bounds ((originalJob M r i).initial s)) u initial
  obtain ⟨a,ha,am⟩ := schedule_run M r l.reverse initial
  obtain ⟨b,hb,bm⟩ := schedule_run M r u.reverse initial
  rw [List.reverse_reverse] at ha hb
  have perm : l.reverse.Perm u.reverse := (List.reverse_perm l).trans ((lp.trans up.symm).trans (List.reverse_perm u).symm)
  have same : a.mem=b.mem := am.trans ((Actual.grid_perm M r initial.mem l.reverse u.reverse perm).trans bm.symm)
  have frame : (IO.FP.io r).Frame vals initial a := by
    intro reg o outside
    rw [am]
    apply grid_frame
    intro row mem
    have hrow := (PublicIO.launch_member r row (lp.mem_iff.mp (List.mem_reverse.mp mem))).1
    intro key side
    by_cases he : reg≠region key
    · exact Or.inl he
    · right
      intro i active eq
      obtain ⟨hh,hc⟩ := (active_iff _ _ i).mp active
      rw [address,address_coordinate] at eq
      cases key
      · have miss := outside.1 (0 : Fin 2)
          (⟨row,hrow⟩,⟨i.1.val,hh⟩,⟨i.2.1.val+(if side then r.half else 0),half_column r side _ hc⟩,()) trivial
        exact (miss.resolve_left (by simpa [region] using he)) eq
      · have miss := outside.1 (1 : Fin 2)
          (⟨row,hrow⟩,⟨i.1.val,hh⟩,⟨i.2.1.val+(if side then r.half else 0),half_column r side _ hc⟩,()) trivial
        exact (miss.resolve_left (by simpa [region] using he)) eq
  refine ⟨?_,?_,a,b,?_,?_,?_,frame,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact safe l lp
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [us]; exact (con.2 bounds).mp (safe u up)
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [us]; exact con.1.symm.trans hb
  · intro o j active
    rw [same]; rfl
  · intro region o outside
    rw [←same]; exact frame region o outside
private def witnessRequest : Request := ⟨1,1,1,1,2,1,1,1,1,1,1⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessRequest).Inputs,
      IO.FP.admissible witnessRequest vals ∧ StandardInputs (IO.FP.io witnessRequest) vals ∧
      ∃ bounds s, (IO.FP.io witnessRequest).InBounds bounds vals ∧ (IO.FP.io witnessRequest).InputCells vals s := by
  let io := IO.FP.io witnessRequest
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _=>Cell.mk .fp32 (.fin 0)
      regs := fun _ _ _=>none
      pids := fun _=>0
      numPids := fun _=>1
      undef := fun d _ _=>defaultValue d }
  let bounds (r : RegionName) := if r∈io.buffers then 2 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j active; change Fin 4 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 4 at i
      fin_cases i
      · change Fin 1 × Fin 1 × Fin 2 × PUnit at j
        rcases j with ⟨r,h,c,u⟩
        fin_cases r <;> fin_cases h <;> fin_cases c <;> cases u <;> decide
      · change Fin 1 × Fin 1 × Fin 2 × PUnit at j
        rcases j with ⟨r,h,c,u⟩
        fin_cases r <;> fin_cases h <;> fin_cases c <;> cases u <;> decide
      · change Fin 1 × Fin 1 × PUnit at j; have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × PUnit at j; have e : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 2 at i; fin_cases i
      all_goals change Fin 1 × Fin 1 × Fin 2 × PUnit at j
      all_goals rcases j with ⟨r,h,c,u⟩
      all_goals fin_cases r <;> fin_cases h <;> fin_cases c <;> cases u <;> decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 4 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.RopeBackwardTransform.RoundedFP
