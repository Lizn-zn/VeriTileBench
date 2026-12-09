import bench.tritonbench_g.fused_layernorm_triton.FPEquiv
import bench.tritonbench_g.fused_layernorm_triton.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.FusedLayernormTriton.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.FusedLayernormTriton FPStages Whole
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
private def prog (hoist : Bool) (p : Pair.Parameters) (pid : Nat) : LaunchProgram :=
  programOf (PairIO.invocation hoist Exact.back Ext.eq p.X p.W p.Bias p.Y p.Mean p.Rstd p.rows p.D p.configuration pid)
private theorem serialized (hoist : Bool) (p : Pair.Parameters) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [launch hoist p] order) :
    ∃ ids : List Nat, ids.Perm (List.range p.rows) ∧ order=ids.map (fun i => (SourcePieces.source hoist p.X p.W p.Bias p.Y p.Mean p.Rstd p.rows p.D p.configuration.block p.configuration.tree,prog hoist p i)) := by
  exact serialization_mapped _ (List.range p.rows) (prog hoist p) (fun g=>g.pids 0)
    (fun i=>by simp [prog,programOf,PairIO.invocation]) order (by simpa [launch,KernelLaunch.ofJobs,prog,List.map_map] using h)

specification equivalence (p : Pair.Parameters) (R : Rules) : original p ≡[R] candidate p := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original p) (candidate p) rfl (fun M=>withEquality M Ext.eq=M) with_eq
  intro M eq allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized Bool.false p (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized Bool.true p (ys vals) (hys vals)
  let c := p.configuration
  have ls : runsOn (xs vals) M=l.map (PairIO.invocation Bool.false M Ext.eq p.X p.W p.Bias p.Y p.Mean p.Rstd p.rows p.D c) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PairIO.invocation,c,eq]
  have rs : runsOn (ys vals) M=r.map (PairIO.invocation Bool.true M Ext.eq p.X p.W p.Bias p.Y p.Mean p.Rstd p.rows p.D c) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PairIO.invocation,c,eq]
  obtain ⟨a,ha,ea⟩ := ReadableWhole.whole_grid Bool.false M Ext.eq initial p.X p.W p.Bias p.Y p.Mean p.Rstd p.rows p.D c.block c.tree c.positive p.separation l
  obtain ⟨b,hb,eb⟩ := ReadableWhole.whole_grid Bool.true M Ext.eq initial p.X p.W p.Bias p.Y p.Mean p.Rstd p.rows p.D c.block c.tree c.positive p.separation r
  have frame (t : State Ext) (order : List Nat) (perm : order.Perm (List.range p.rows))
      (h : GridEffect M Ext.eq initial t p.X p.W p.Bias p.Y p.Mean p.Rstd p.D c.block (ReadableStatistics.legacyTree c.tree) order) : (IO.FP.io p).Frame vals initial t := by
    intro q off outside
    apply h.frame
    intro row hr
    have legal := List.mem_range.mp (perm.subset hr)
    refine ⟨outside.1 (0 : Fin 3) (⟨row,legal⟩,()) trivial,outside.1 (1 : Fin 3) (⟨row,legal⟩,()) trivial,?_⟩
    by_cases same : q≠p.Y
    · exact Or.inl same
    · exact Or.inr (fun col hc=>(outside.1 (2 : Fin 3) (⟨row,legal⟩,⟨col,hc⟩,()) trivial).resolve_left same)
  have safe (hoist : Bool) (order : List Nat) (perm : order.Perm (List.range p.rows)) :
      ScheduleSafe bounds (order.map (PairIO.invocation hoist M Ext.eq p.X p.W p.Bias p.Y p.Mean p.Rstd p.rows p.D c)) initial := by
    apply PairIO.schedule_safe
    · intro r j hr hj; exact bounded.2.1 (0 : Fin 3) (⟨r,hr⟩,⟨j,hj⟩,()) trivial
    · intro j hj; exact bounded.2.1 (1 : Fin 3) (⟨j,hj⟩,()) trivial
    · intro j hj; exact bounded.2.1 (2 : Fin 3) (⟨j,hj⟩,()) trivial
    · intro r j hr hj; exact bounded.2.2.1 (2 : Fin 3) (⟨r,hr⟩,⟨j,hj⟩,()) trivial
    · intro r hr; exact bounded.2.2.1 (0 : Fin 3) (⟨r,hr⟩,()) trivial
    · intro r hr; exact bounded.2.2.1 (1 : Fin 3) (⟨r,hr⟩,()) trivial
    · exact fun i hi=>List.mem_range.mp (perm.subset hi)
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a l lp ea,frame b r rp eb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact safe Bool.false l lp
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact safe Bool.true r rp
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls,PairIO.schedule_eq]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs,PairIO.schedule_eq]; exact hb
  · intro o j _; change Fin 3 at o; fin_cases o
    · change mapCell id (a.mem p.Mean j.1.val)=mapCell id (b.mem p.Mean j.1.val)
      rw [ea.mean _ (lp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)),eb.mean _ (rp.mem_iff.mpr (List.mem_range.mpr j.1.isLt))]
    · change mapCell id (a.mem p.Rstd j.1.val)=mapCell id (b.mem p.Rstd j.1.val)
      rw [ea.rstd _ (lp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)),eb.rstd _ (rp.mem_iff.mpr (List.mem_range.mpr j.1.isLt))]
    · change mapCell id (a.mem p.Y (j.2.1.val+p.D*j.1.val))=mapCell id (b.mem p.Y (j.2.1.val+p.D*j.1.val))
      rw [ea.output _ (lp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)) _ j.2.1.isLt,eb.output _ (rp.mem_iff.mpr (List.mem_range.mpr j.1.isLt)) _ j.2.1.isLt]

private def witnessParameters : Pair.Parameters :=
  ⟨"X","W","Bias","Y","Mean","Rstd",1,1,by decide,
    ⟨1024,Or.inl rfl,.leaf ⟨0,by decide⟩⟩,by
      refine ⟨by decide,by decide,by decide,?_⟩
      intro reg h; rcases h with h|h|h <;> subst reg <;> decide⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessParameters).Inputs,
      IO.FP.admissible witnessParameters vals ∧ StandardInputs (IO.FP.io witnessParameters) vals ∧
      ∃ bounds s, (IO.FP.io witnessParameters).InBounds bounds vals ∧ (IO.FP.io witnessParameters).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessParameters).Inputs := fun i _ => defaultValue (IO.FP.io witnessParameters).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessParameters).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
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
end VeriTile.Bench.Repairs.FusedLayernormTriton.RoundedFP
