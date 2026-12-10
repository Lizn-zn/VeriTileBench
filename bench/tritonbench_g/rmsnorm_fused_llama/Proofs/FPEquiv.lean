import bench.tritonbench_g.rmsnorm_fused_llama.FPEquiv
import bench.tritonbench_g.rmsnorm_fused_llama.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.RmsnormFusedLlama.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 30000
private theorem own (N row k : Nat) (pos : 0<N) (hk : k<N) : (row*N+k)/N=row := by
  rw [Nat.add_comm,Nat.add_mul_div_right _ _ pos,Nat.div_eq_of_lt hk,Nat.zero_add]
private theorem grid_result (A : Algebra Ext) (side : Bool) (X Y W : RegionName) (rows N B : Nat) (eps : Ext)
    (pos : 0<N) (cover : N≤B) (xy : X≠Y) (wy : W≠Y) (ids : List Nat) (s : State Ext) :
    ∃ t, runSchedule (ids.map (NativeIO.launch A side X Y W rows N B eps)) s=some t ∧
      (∀ row∈ids,∀ k,k<N → t.mem Y (row*N+k)=Cell.mk .real (RuntimeRow.value A s X W row N B eps k)) ∧
      (∀ r o,r≠Y ∨ o/N∉ids → t.mem r o=s.mem r o) := by
  induction ids generalizing s with
  | nil => exact ⟨s,rfl,by simp,fun _ _ _=>rfl⟩
  | cons row ids ih =>
    let base := RuntimeGrid.setup rows row s
    obtain ⟨u,ru,mu⟩ := RuntimeRow.complete A base X Y W N B eps pos cover
    change u.mem=(RuntimeRow.block A base X Y W row N B eps).mem at mu
    have ru' : (NativeIO.launch A side X Y W rows N B eps row).run s=some u := by
      cases side
      · exact ru
      · exact (RuntimeCandidate.typed A X Y W N B _).trans ru
    have first_frame (r : RegionName) (o : Nat) (h : r≠Y ∨ o/N≠row) : u.mem r o=s.mem r o := by
      rw [mu]
      apply RuntimeGrid.block_frame
      exact h.imp_right (fun h k hk eq=>h (eq ▸ own N row k pos hk))
    have hx : u.mem X=s.mem X := funext fun o=>first_frame X o (Or.inl xy)
    have hw : u.mem W=s.mem W := funext fun o=>first_frame W o (Or.inl wy)
    obtain ⟨t,rt,vt,ft⟩ := ih u
    refine ⟨t,?_,?_,?_⟩
    · simp only [List.map_cons,runSchedule,ru',Option.bind_some]; exact rt
    · intro r hr k hk
      by_cases hin : r∈ids
      · rw [vt r hin k hk,RuntimeGrid.value_congr A u s X W r N B eps k hk hx hw]
      · have eq : r=row := (List.mem_cons.mp hr).resolve_right hin
        subst r
        rw [ft Y _ (Or.inr (by simpa [own N row k pos hk] using hin)),mu]
        rw [RuntimeGrid.block_read A base X Y W row N B eps cover k hk]
        exact congrArg (Cell.mk .real) (RuntimeGrid.value_congr A base s X W row N B eps k hk rfl rfl)
    · intro r o miss
      have mt := miss.imp_right (fun h hi=>h (List.mem_cons_of_mem _ hi))
      have mh := miss.imp_right (fun h eq=>h (List.mem_cons.mpr (Or.inl eq)))
      exact (ft r o mt).trans (first_frame r o mh)
private def prog (side : Bool) (X Y W : RegionName) (rows N : Nat) (eps : Ext) (pid : Nat) : LaunchProgram :=
  programOf (NativeIO.launch Exact.back side X Y W rows N 16384 eps pid) (NativeIO.launch Exact.back side X Y W rows N 16384 eps pid).arguments
private theorem serialized (side : Bool) (X Y W : RegionName) (rows N : Nat) (eps : Ext) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations (NativeIO.source side X Y W N 16384) (NativeIO.schedule Exact.back side X Y W rows N 16384 eps rows)] order) :
    ∃ ids : List Nat, ids.Perm (List.range rows) ∧ order=ids.map (fun i=>(NativeIO.source side X Y W N 16384,prog side X Y W rows N eps i)) := by
  exact serialization_mapped _ (List.range rows) (prog side X Y W rows N eps) (fun g=>g.pids 0)
    (fun i=>by simp [prog,programOf,NativeIO.launch]) order (by simpa [KernelLaunch.ofInvocations,NativeIO.schedule,prog,List.map_map] using h)

specification equivalence (X Y W : RegionName) (rows N : Nat) (eps : Ext) (R : Rules) : original X Y W rows N eps ≡[R] candidate X Y W rows N eps := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original X Y W rows N eps) (candidate X Y W rows N eps) rfl
  intro A allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized Bool.false X Y W rows N eps (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized Bool.true X Y W rows N eps (ys vals) (hys vals)
  have ls : runsOn (xs vals) A=l.map (NativeIO.launch A Bool.false X Y W rows N 16384 eps) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,NativeIO.launch]
  have rs : runsOn (ys vals) A=r.map (NativeIO.launch A Bool.true X Y W rows N 16384 eps) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,NativeIO.launch]
  obtain ⟨a,ha,va,fa⟩ := grid_result A Bool.false X Y W rows N 16384 eps dom.1.1 dom.1.2.1 dom.1.2.2.1 dom.1.2.2.2 l initial
  obtain ⟨b,hb,vb,fb⟩ := grid_result A Bool.true X Y W rows N 16384 eps dom.1.1 dom.1.2.1 dom.1.2.2.1 dom.1.2.2.2 r initial
  have frame (t : State Ext) (ids : List Nat) (perm : ids.Perm (List.range rows)) (h : ∀ reg o,reg≠Y ∨ o/N∉ids → t.mem reg o=initial.mem reg o) : (IO.FP.io X Y W rows N).Frame vals initial t := by
    intro reg off outside
    apply h
    by_cases eq : reg=Y
    · right
      intro member
      have hr := List.mem_range.mp (perm.subset member)
      have hc := Nat.mod_lt off dom.1.1
      have miss := outside.1 (0 : Fin 1) (⟨off/N,hr⟩,⟨off%N,hc⟩,()) trivial
      apply miss.resolve_left (not_not.mpr eq)
      change off=off/N*N+off%N
      simpa [Nat.mul_comm] using (Nat.div_add_mod off N).symm
    · exact Or.inl eq
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a l lp fa,frame b r rp fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) A) initial; rw [ls]; exact NativePublicIO.schedule_safe A Bool.false X Y W rows N 16384 eps dom.1.1 dom.1.2.1 vals bounds bounded l (fun _ h=>List.mem_range.mp (lp.subset h)) initial
  · change ScheduleSafe bounds (runsOn (ys vals) A) initial; rw [rs]; exact NativePublicIO.schedule_safe A Bool.true X Y W rows N 16384 eps dom.1.1 dom.1.2.1 vals bounds bounded r (fun _ h=>List.mem_range.mp (rp.subset h)) initial
  · change runSchedule (runsOn (xs vals) A) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) A) initial=some b; rw [rs]; exact hb
  · intro o j _; change Fin 1 at o; fin_cases o
    change mapCell id (a.mem Y (j.1.val*N+j.2.1.val))=mapCell id (b.mem Y (j.1.val*N+j.2.1.val))
    rw [va _ (lp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)) _ j.2.1.isLt,vb _ (rp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)) _ j.2.1.isLt]

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io "X" "Y" "W" 1 1).Inputs,
      IO.FP.admissible "X" "Y" "W" 1 1 vals ∧ StandardInputs (IO.FP.io "X" "Y" "W" 1 1) vals ∧
      ∃ bounds s, (IO.FP.io "X" "Y" "W" 1 1).InBounds bounds vals ∧ (IO.FP.io "X" "Y" "W" 1 1).InputCells vals s := by
  classical
  let vals : (IO.FP.io "X" "Y" "W" 1 1).Inputs := fun i _ => defaultValue (IO.FP.io "X" "Y" "W" 1 1).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io "X" "Y" "W" 1 1).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,⟨by decide,by decide,by decide,by decide⟩,?_,bounds,s,?_,?_⟩
  · intro i j _; change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 2 at i; fin_cases i
      · change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.RmsnormFusedLlama.RoundedFP
