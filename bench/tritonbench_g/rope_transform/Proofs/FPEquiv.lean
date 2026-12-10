import bench.tritonbench_g.rope_transform.FPEquiv
import bench.tritonbench_g.rope_transform.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.RopeTransform.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
private theorem row_preserved (M : Algebra Ext) (r : Request) (s : State Ext) (a b : Nat) (different : a≠b) (key : Bool) (h c : Nat) (hh : h<r.heads key) (hc : c<r.dimension) :
    (Grid.step M r a s).mem (region key) (r.offset key b h c)=s.mem (region key) (r.offset key b h c) := by
  apply frame M r (Grid.setup r a s)
  change RowOutside r a (region key) (r.offset key b h c)
  intro target
  by_cases eq : target=key
  · subst target; right
    have w := offset_window r key b h c hh hc
    by_cases order : b<a
    · left; exact lt_of_lt_of_le w.2 (Nat.mul_le_mul_right _ (by omega))
    · right; exact le_trans (Nat.mul_le_mul_right _ (by omega)) w.1
  · left; cases key <;> cases target <;> simp_all [region]
private theorem value_preserved (M : Algebra Ext) (r : Request) (s : State Ext) (a b : Nat) (different : a≠b) (key second : Bool) (h j : Nat) (hh : h<r.heads key) (hj : j<r.half) :
    value M r (Grid.step M r a s) key b h second j=value M r s key b h second j := by
  have h0 : j<r.dimension := by unfold Request.dimension; omega
  have h1 : j+r.half<r.dimension := by unfold Request.dimension; omega
  have coef (name : RegionName) (hn : name="C" ∨ name="S") (o : Nat) : (Grid.step M r a s).mem name o=s.mem name o := by
    apply frame M r (Grid.setup r a s)
    intro k; left; rcases hn with hn|hn <;> subst name <;> cases k <;> decide
  unfold value
  rw [row_preserved M r s a b different key h j hh h0,row_preserved M r s a b different key h (j+r.half) hh h1,
    coef "C" (Or.inl rfl),coef "S" (Or.inr rfl)]
private theorem grid_result (M : Algebra Ext) (r : Request) (ids : List Nat) (distinct : ids.Nodup) (s : State Ext) :
    ∃ t, runSchedule (ids.map (PublicIO.invocation M r)) s=some t ∧
      (∀ key a h second j, a∈ids → h<r.heads key → j<r.half →
        t.mem (region key) (r.offset key a h (r.column second j))=Cell.mk .fp32 (value M r s key a h second j)) ∧
      (∀ name off, (∀ a∈ids, RowOutside r a name off) → t.mem name off=s.mem name off) := by
  induction ids generalizing s with
  | nil => exact ⟨s,rfl,by simp,fun _ _ _=>rfl⟩
  | cons row ids ih =>
    have nod := List.nodup_cons.mp distinct
    let u := Grid.step M r row s
    obtain ⟨t,rt,vt,ft⟩ := ih nod.2 u
    refine ⟨t,?_,?_,?_⟩
    · simp only [List.map_cons,runSchedule,PublicIO.invocation_run,Option.bind_some]; exact rt
    · intro key a h second j ha hh hj
      by_cases mem : a∈ids
      · rw [vt key a h second j mem hh hj]
        exact congrArg (Cell.mk .fp32) (value_preserved M r s row a (fun eq=>nod.1 (eq.symm ▸ mem)) key second h j hh hj)
      · have eq : a=row := (List.mem_cons.mp ha).resolve_right mem
        subst a
        have keep : ∀ a∈ids, RowOutside r a (region key) (r.offset key row h (r.column second j)) := by
          intro a ha target
          by_cases same : target=key
          · subst target; right
            have w := offset_window r key row h (r.column second j) hh (column_lt r second j hj)
            by_cases order : row<a
            · left; exact lt_of_lt_of_le w.2 (Nat.mul_le_mul_right _ (by omega))
            · right
              have ne : row≠a := fun e=>nod.1 (e.symm ▸ ha)
              exact le_trans (Nat.mul_le_mul_right _ (by omega)) w.1
          · left; cases key <;> cases target <;> simp_all [region]
        rw [ft _ _ keep]
        exact readback M r (Grid.setup r row s) key second h j hh hj
    · intro name off outside
      exact (ft name off (fun a ha=>outside a (List.mem_cons_of_mem _ ha))).trans
        (frame M r (Grid.setup r row s) name off (outside row (by simp)))
private theorem schedule_safe (M : Algebra Ext) (r : Request) (vals : (IO.FP.io r).Inputs) (bounds : RegionName → Nat) (bounded : (IO.FP.io r).InBounds bounds vals)
    (ids : List Nat) (legal : ∀ row∈ids,row<r.rows) (s : State Ext) : ScheduleSafe bounds (ids.map (PublicIO.invocation M r)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons row ids ih =>
    refine ⟨?_,fun t _=>ih (fun a ha=>legal a (by simp [ha])) t⟩
    have rowBound := legal row (by simp)
    have seq := PublicIO.sequence_positive r row rowBound
    apply SourceSafety.source_safe M r (Grid.setup r row s) bounds
    · intro sine j hj
      have tableRow := Nat.mod_lt row seq
      cases sine
      · exact bounded.2.1 (2 : Fin 4) (⟨row%r.sequence,tableRow⟩,⟨j.val,hj⟩,()) (by change 0<r.rows; omega)
      · exact bounded.2.1 (3 : Fin 4) (⟨row%r.sequence,tableRow⟩,⟨j.val,hj⟩,()) (by change 0<r.rows; omega)
    · intro key side h j hh hj
      have column := column_lt r side j.val hj
      cases key
      · exact bounded.2.1 (0 : Fin 4) (⟨row,rowBound⟩,⟨h.val,hh⟩,⟨r.column side j.val,column⟩,()) trivial
      · exact bounded.2.1 (1 : Fin 4) (⟨row,rowBound⟩,⟨h.val,hh⟩,⟨r.column side j.val,column⟩,()) trivial
private def prog (r : Request) (pid : Nat) : LaunchProgram := programOf (PublicIO.invocation Exact.back r pid) (PublicIO.invocation Exact.back r pid).arguments
private theorem serialized (r : Request) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram)) (h : Serialization [.ofInvocations k (jobs r)] order) :
    ∃ ids : List Nat, ids.Perm (List.range r.rows) ∧ order=ids.map (fun i=>(k,prog r i)) := by
  exact serialization_mapped k (List.range r.rows) (prog r) (fun g=>g.pids 0) (fun i=>by simp [prog,programOf,PublicIO.invocation]) order (by simpa [KernelLaunch.ofInvocations,jobs,prog,List.map_map] using h)

specification equivalence (r : Request) (R : Rules) : original r ≡[R] candidate r := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original r) (candidate r) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized r (kernel r) (xs vals) (hxs vals)
  obtain ⟨q,qp,qe⟩ := serialized r (IndexCSE.candidate r.parameters) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (PublicIO.invocation M r) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PublicIO.invocation]
  have rs : runsOn (ys vals) M=q.map (PairIO.candidateInvocation M r) := by
    rw [qe]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PairIO.candidateInvocation,PublicIO.invocation]
  obtain ⟨a,ha,va,fa⟩ := grid_result M r l (lp.nodup_iff.mpr (List.nodup_range)) initial
  obtain ⟨b,hb,vb,fb⟩ := grid_result M r q (qp.nodup_iff.mpr (List.nodup_range)) initial
  have frame (t : State Ext) (ids : List Nat) (perm : ids.Perm (List.range r.rows)) (h : ∀ name off,(∀ a∈ids,RowOutside r a name off) → t.mem name off=initial.mem name off) : (IO.FP.io r).Frame vals initial t := by
    intro name offset outside
    apply h
    intro a member key
    by_cases same : name=region key
    · right; right
      have capacity : r.rows*r.stride key≤offset := by
        by_contra notBound
        obtain ⟨row,head,col,hr,hh,hc,address⟩ := PublicIO.dense_coordinate r key offset (by omega)
        cases key
        · have excluded := outside.1 (0 : Fin 2) (⟨row,hr⟩,⟨head,hh⟩,⟨col,hc⟩,()) trivial
          exact excluded.elim (fun h=>h same) (fun h=>h address.symm)
        · have excluded := outside.1 (1 : Fin 2) (⟨row,hr⟩,⟨head,hh⟩,⟨col,hc⟩,()) trivial
          exact excluded.elim (fun h=>h same) (fun h=>h address.symm)
      exact le_trans (Nat.mul_le_mul_right _ (by have := List.mem_range.mp (perm.subset member); omega)) capacity
    · exact Or.inl same
  have cell_same (key : Bool) (row h col : Nat) (hr : row<r.rows) (hh : h<r.heads key) (hc : col<r.dimension) : a.mem (region key) (r.offset key row h col)=b.mem (region key) (r.offset key row h col) := by
    let j := if col<r.half then col else col-r.half
    have hj : j<r.half := by dsimp [j]; unfold Request.dimension at hc; split <;> omega
    have column : r.column (decide (r.half≤col)) j=col := by
      dsimp [Request.column,j]
      by_cases low : col<r.half
      · simp [low,show ¬r.half≤col from by omega]
      · simp [low,show r.half≤col from by omega]
    rw [←column]
    rw [va key row h _ j (lp.mem_iff.mpr (List.mem_range.mpr hr)) hh hj,vb key row h _ j (qp.mem_iff.mpr (List.mem_range.mpr hr)) hh hj]
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a l lp fa,frame b q qp fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact schedule_safe M r vals bounds bounded l (fun _ h=>List.mem_range.mp (lp.subset h)) initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact (PairIO.schedule_safe M r q bounds initial).mp (schedule_safe M r vals bounds bounded q (fun _ h=>List.mem_range.mp (qp.subset h)) initial)
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]; exact (PairIO.schedule_run M r q initial).trans hb
  · intro o j _; change Fin 2 at o; fin_cases o
    · exact congrArg (mapCell id) (cell_same Bool.false j.1.val j.2.1.val j.2.2.1.val j.1.isLt j.2.1.isLt j.2.2.1.isLt)
    · exact congrArg (mapCell id) (cell_same Bool.true j.1.val j.2.1.val j.2.2.1.val j.1.isLt j.2.1.isLt j.2.2.1.isLt)

private def witnessRequest : Request := ⟨1,1,1,1,1,by decide,by decide,by decide⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessRequest).Inputs,
      IO.FP.admissible witnessRequest vals ∧ StandardInputs (IO.FP.io witnessRequest) vals ∧
      ∃ bounds s, (IO.FP.io witnessRequest).InBounds bounds vals ∧ (IO.FP.io witnessRequest).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessRequest).Inputs := fun i _ => defaultValue (IO.FP.io witnessRequest).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .fp32 (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessRequest).buffers then 2 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j _; change Fin 4 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 4 at i; fin_cases i
      · change Fin 1 × Fin 1 × Fin 2 × PUnit at j
        have a := j.1.isLt; have b := j.2.1.isLt; have c := j.2.2.1.isLt
        change j.1.val*2+j.2.1.val*2+j.2.2.1.val<2; omega
      · change Fin 1 × Fin 1 × Fin 2 × PUnit at j
        have a := j.1.isLt; have b := j.2.1.isLt; have c := j.2.2.1.isLt
        change j.1.val*2+j.2.1.val*2+j.2.2.1.val<2; omega
      · change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _; change Fin 2 at i; fin_cases i <;> change Fin 1 × Fin 1 × Fin 2 × PUnit at j <;>
        have a := j.1.isLt <;> have b := j.2.1.isLt <;> have c := j.2.2.1.isLt <;>
        change j.1.val*2+j.2.1.val*2+j.2.2.1.val<2 <;> omega
    · intro i; exact i.elim0
  · intro i j _; change Fin 4 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.RopeTransform.RoundedFP
