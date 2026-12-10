import bench.tritonbench_g.layer_norm_welfold.FPEquiv
import bench.tritonbench_g.layer_norm_welfold.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.LayerNormWelfold.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Reuse
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
private theorem with_eq (r : Rounding) (plans : Plans) :
    withEquality (RoundedKernelPair.backend r plans) Ext.eq = RoundedKernelPair.backend r plans := by
  let M := RoundedKernelPair.backend r plans
  have e : (withEquality M Ext.eq).compareEq=M.compareEq := by
    funext p d
    simp [withEquality,M,RoundedKernelPair.backend,FP.ScalarReduction.algebra,algebraOf]
  unfold withEquality
  calc
    _ = {M with compareEq:=M.compareEq} := congrArg (fun f=>{M with compareEq:=f}) e
    _ = M := by cases M; rfl
private def prog (reuse : Bool) (Y Mean Rstd : RegionName) (S D : Nat) (c : Configuration) (pid : Nat) : LaunchProgram :=
  programOf (PairIO.invocation Exact.back reuse Y Mean Rstd S D c.block c.tree pid)
private theorem serialized (reuse : Bool) (Y Mean Rstd : RegionName) (S D : Nat) (c : Configuration) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [launch reuse Y Mean Rstd S D c] order) :
    ∃ ids : List Nat, ids.Perm (List.range S) ∧ order=ids.map (fun i => (SourceCode.selected reuse "X" "W" "Bias" Y Mean Rstd S D c.block (Readable.tree c.tree),prog reuse Y Mean Rstd S D c i)) := by
  exact serialization_mapped _ (List.range S) (prog reuse Y Mean Rstd S D c) (fun g=>g.pids 0)
    (fun i=>by simp [prog,programOf,PairIO.invocation]) order (by simpa [launch,KernelLaunch.ofJobs,prog,List.map_map] using h)
private def inv (M : Algebra Ext) (reuse : Bool) (Y Mean Rstd : RegionName) (S D : Nat) (c : Configuration) (pid : Nat) : Invocation Ext :=
  { PairIO.invocation M reuse Y Mean Rstd S D c.block c.tree pid with backend := M }
private theorem schedule_eq (M : Algebra Ext) (reuse : Bool) (Y Mean Rstd : RegionName) (S D : Nat) (c : Configuration) (rows : List Nat) (s : State Ext) :
    runSchedule (rows.map (inv M reuse Y Mean Rstd S D c)) s = SourceCode.runRows M (SourceCode.selected reuse "X" "W" "Bias" Y Mean Rstd S D c.block (Readable.tree c.tree)) rows s := by
  induction rows generalizing s with
  | nil => rfl
  | cons row rows ih =>
    simp only [List.map_cons,runSchedule,SourceCode.runRows]
    change (exec M _ (atRow s row)).bind _ = _
    congr 1
    funext s
    exact ih s
private theorem schedule_safe (M : Algebra Ext) (eq : withEquality M Ext.eq=M) (reuse : Bool) (Y Mean Rstd : RegionName) (S D : Nat) (c : Configuration)
    (sep : Separation "X" "W" "Bias" Y Mean Rstd) (vals : (IO.FP.io Y Mean Rstd S D c).Inputs) (bounds : RegionName → Nat)
    (bounded : (IO.FP.io Y Mean Rstd S D c).InBounds bounds vals) (rows : List Nat) (legal : ∀ row∈rows,row<S) (s : State Ext) :
    ScheduleSafe bounds (rows.map (inv M reuse Y Mean Rstd S D c)) s := by
  induction rows generalizing s with
  | nil => trivial
  | cons row rows ih =>
    refine ⟨?_,fun t _=>ih (fun r hr=>legal r (List.mem_cons_of_mem _ hr)) t⟩
    have hr := legal row List.mem_cons_self
    change TraceSafe M bounds _ (atRow s row)
    rw [←eq]
    apply Readable.source_safe M Ext.eq reuse (atRow s row) "X" "W" "Bias" Y Mean Rstd S D c.block c.tree (sep.inputs "X" (.inl rfl)).1 bounds
    · intro j hj; exact bounded.2.1 (0 : Fin 3) (⟨row,hr⟩,⟨j,hj⟩,()) trivial
    · intro j hj; exact bounded.2.1 (1 : Fin 3) (⟨j,hj⟩,()) trivial
    · intro j hj; exact bounded.2.1 (2 : Fin 3) (⟨j,hj⟩,()) trivial
    · intro j hj; exact bounded.2.2.1 (2 : Fin 3) (⟨row,hr⟩,⟨j,hj⟩,()) trivial
    · exact bounded.2.2.1 (0 : Fin 3) (⟨row,hr⟩,()) trivial
    · exact bounded.2.2.1 (1 : Fin 3) (⟨row,hr⟩,()) trivial

specification equivalence (Y Mean Rstd : RegionName) (S D : Nat) (c : Configuration) (R : Rules) : original Y Mean Rstd S D c ≡[R] candidate Y Mean Rstd S D c := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original Y Mean Rstd S D c) (candidate Y Mean Rstd S D c) rfl (fun M=>withEquality M Ext.eq=M) with_eq
  intro M eq allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized Bool.false Y Mean Rstd S D c (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized Bool.true Y Mean Rstd S D c (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (inv M Bool.false Y Mean Rstd S D c) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,inv,PairIO.invocation]
  have rs : runsOn (ys vals) M=r.map (inv M Bool.true Y Mean Rstd S D c) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,inv,PairIO.invocation]
  obtain ⟨a,ha,ea⟩ := Readable.whole_grid M Ext.eq initial "X" "W" "Bias" Y Mean Rstd S D c.block c.tree Bool.false c.positive dom.1 l
  obtain ⟨b,hb,eb⟩ := Readable.whole_grid M Ext.eq initial "X" "W" "Bias" Y Mean Rstd S D c.block c.tree Bool.true c.positive dom.1 r
  have perm_effect (t : State Ext) (rows : List Nat) (perm : rows.Perm (List.range S))
      (h : GridEffect M initial t "X" "W" "Bias" Y Mean Rstd D c.block c.tree rows) : GridEffect M initial t "X" "W" "Bias" Y Mean Rstd D c.block c.tree (List.range S) := by
    exact ⟨fun row hr=>h.mean row (perm.mem_iff.mpr hr),fun row hr=>h.rstd row (perm.mem_iff.mpr hr),
      fun row hr=>h.output row (perm.mem_iff.mpr hr),fun q off miss=>h.frame q off fun row hr=>miss row (perm.mem_iff.mp hr)⟩
  have eaf := perm_effect a l lp ea
  have ebf := perm_effect b r rp eb
  have hm := Readable.memory_unique M initial a b "X" "W" "Bias" Y Mean Rstd D c.block c.tree (List.range S) eaf ebf
  have frame (t : State Ext) (h : GridEffect M initial t "X" "W" "Bias" Y Mean Rstd D c.block c.tree (List.range S)) : (IO.FP.io Y Mean Rstd S D c).Frame vals initial t := by
    intro q off outside
    apply h.frame
    intro row hr
    have legal := List.mem_range.mp hr
    refine ⟨outside.1 (0 : Fin 3) (⟨row,legal⟩,()) trivial,outside.1 (1 : Fin 3) (⟨row,legal⟩,()) trivial,?_⟩
    by_cases same : q≠Y
    · exact Or.inl same
    · exact Or.inr (fun col hc=>(outside.1 (2 : Fin 3) (⟨row,legal⟩,⟨col,hc⟩,()) trivial).resolve_left same)
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a eaf,frame b ebf⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact schedule_safe M eq Bool.false Y Mean Rstd S D c dom.1 vals bounds bounded l (fun i h=>List.mem_range.mp (lp.subset h)) initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact schedule_safe M eq Bool.true Y Mean Rstd S D c dom.1 vals bounds bounded r (fun i h=>List.mem_range.mp (rp.subset h)) initial
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls,schedule_eq,←eq]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs,schedule_eq,←eq]; exact hb
  · intro o j _; change mapCell id (a.mem _ _) = mapCell id (b.mem _ _); rw [hm]

private def witnessConfig : Configuration := ⟨1024,.leaf ⟨0,by decide⟩,Or.inl rfl⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io "Y" "Mean" "Rstd" 1 1 witnessConfig).Inputs,
      IO.FP.admissible "Y" "Mean" "Rstd" 1 1 witnessConfig vals ∧ StandardInputs (IO.FP.io "Y" "Mean" "Rstd" 1 1 witnessConfig) vals ∧
      ∃ bounds s, (IO.FP.io "Y" "Mean" "Rstd" 1 1 witnessConfig).InBounds bounds vals ∧ (IO.FP.io "Y" "Mean" "Rstd" 1 1 witnessConfig).InputCells vals s := by
  classical
  let vals : (IO.FP.io "Y" "Mean" "Rstd" 1 1 witnessConfig).Inputs := fun i _ => defaultValue (IO.FP.io "Y" "Mean" "Rstd" 1 1 witnessConfig).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io "Y" "Mean" "Rstd" 1 1 witnessConfig).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨by decide,by decide,by decide,?_⟩
    intro reg h; rcases h with h|h|h <;> subst reg <;> decide
  · intro i j _; change Fin 3 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 3 at i; fin_cases i
      · change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _; change Fin 3 at i; fin_cases i
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 3 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.LayerNormWelfold.RoundedFP
