import bench.tritonbench_g.rotary_transform_ops.Proofs.RoundedSchedule
import bench.tritonbench_g.rotary_transform_ops.Proofs.RoundedSafety
import bench.tritonbench_g.rotary_transform_ops.Proofs.XorSafety
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.RotaryTransformOps.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open ProgramModel (MetadataBinding)
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000

private theorem serialized (c : Config) (k : ComputeKernel) (order : List (ComputeKernel×LaunchProgram))
    (nonempty : ¬(c.shape.total=0 ∨ c.shape.half=0)) (ser : Serialization (launches k c) order) :
    ∃ ids : List Program,ids.Perm (programs c) ∧ order=ids.map (fun i=>(k,Actual.program c i)) := by
  apply serialization_mapped k (programs c) (Actual.program c) (fun g=>(g.pids 0,g.pids 1,g.pids 2))
    (fun i=>by cases i; rfl) order
  simpa only [launches,if_neg nonempty] using ser

private theorem grid_safe (M : Algebra Ext) (c : Config) (valid : c.Valid) (cu64 off64 : Bool)
    (bounds : RegionName → Nat)
    (hx : ∀ i,i<Host.size c.shape → i<bounds "x")
    (hco : ∀ i,i<(c.shape.coefficientRows*c.shape.half) → i<bounds "cos")
    (hsn : ∀ i,i<(c.shape.coefficientRows*c.shape.half) → i<bounds "sin")
    (hcu : c.shape.varlen=Bool.true → ∀ i,i≤c.shape.batches → i<bounds "cu")
    (hoff : c.shape.offsetTensor=Bool.true → ∀ i,i<c.shape.batches → i<bounds "offsets")
    (ho : ∀ b row h col,b<c.shape.batches → row<c.length b → h<c.shape.heads → col<2*c.shape.half →
      c.shape.address (c.start b+row) h col<bounds ((KernelAlgebra.regionName c.shape.output)))
    (jobs : List Program) (legal : ∀ pid∈jobs,pid∈programs c)
    (initial : State Ext) (md : MetadataBinding c initial) :
    ScheduleSafe bounds (jobs.map (Actual.job M c cu64 off64)) initial := by
  induction jobs generalizing initial with
  | nil => trivial
  | cons pid jobs ih =>
    have member := legal pid (by simp)
    let entry := (Actual.job M c cu64 off64 pid).initial initial
    have b : entry.pids 1<c.shape.batches := List.mem_range.mp (List.mem_product.mp (List.mem_product.mp member).2).1
    have h : entry.pids 2<c.shape.heads := List.mem_range.mp (List.mem_product.mp (List.mem_product.mp member).2).2
    have emd : MetadataBinding c entry := ⟨md.cumulative,md.offsets⟩
    refine ⟨?_,?_⟩
    · apply Actual.source_safe M c.shape bounds entry _ (fun hv=>hcu hv _ (by omega)) (fun ht=>hoff ht _ b) cu64 off64
      constructor
      · intro lane col active
        have hr : ProgramModel.row c.shape entry lane<c.length (entry.pids 1) := by
          simpa only [ProgramModel.length_eq c valid entry emd b,Int.ofNat_lt] using active.1
        have hd : col<c.shape.width := lt_of_lt_of_le active.2 valid.rotary
        rw [ProgramModel.offset_eq c entry emd b]
        refine ⟨hx _ (Host.address_bound c.shape _ _ _ (row_bound c valid _ _ b hr) h hd),?_⟩
        have reg : TypedExecution.outputRegion c.shape=KernelAlgebra.regionName c.shape.output := by
          cases hi : c.shape.inplace <;> simp [TypedExecution.outputRegion,KernelAlgebra.regionName,Shape.output,hi]
        rw [reg]
        exact ho _ _ _ _ b hr h active.2
      · intro lane pair active
        have bnd := IOGeometry.coefficient c entry emd b lane pair active
        exact ⟨hco _ bnd,hsn _ bnd⟩
    · intro next ran
      obtain ⟨t,run,mt,_,_⟩ := Actual.program_data c valid M pid member cu64 off64 initial md
      have eq : next=t := Option.some.inj (ran.symm.trans run)
      subst next
      exact ih (fun q hq=>legal q (by simp [hq])) t mt

specification equivalence (c : Config) (cu64 off64 : Bool) (R : Rules) :
    original c cu64 off64 ≡[R] candidate c cu64 off64 := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original c cu64 off64) (candidate c cu64 off64) rfl
  intro M allowed xs ys hxs hys vals dom bounds inb initial cells
  by_cases empty : c.shape.total=0 ∨ c.shape.half=0
  · have hl : xs vals=[] := by
      have h:=hxs vals
      change Serialization (launches _ c) (xs vals) at h
      rw [launches,if_pos empty] at h
      generalize eq : xs vals=order at h ⊢
      cases h
      rfl
    have hu : ys vals=[] := by
      have h:=hys vals
      change Serialization (launches _ c) (ys vals) at h
      rw [launches,if_pos empty] at h
      generalize eq : ys vals=order at h ⊢
      cases h
      rfl
    refine ⟨?_,?_,initial,initial,?_,?_,?_,?_,?_⟩
    · change ScheduleSafe bounds (runsOn (xs vals) M) initial
      rw [hl]; trivial
    · change ScheduleSafe bounds (runsOn (ys vals) M) initial
      rw [hu]; trivial
    · change runSchedule (runsOn (xs vals) M) initial=some initial
      rw [hl]; rfl
    · change runSchedule (runsOn (ys vals) M) initial=some initial
      rw [hu]; rfl
    · intro o j active; rfl
    · intro r o outside; rfl
    · intro r o outside; rfl
  obtain ⟨l,lp,le⟩ := serialized c (TypedExecution.kernel c.shape cu64 off64) (xs vals) empty (hxs vals)
  obtain ⟨u,up,ue⟩ := serialized c (XorPair.kernel c.shape cu64 off64) (ys vals) empty (hys vals)
  have valid := dom.1.1
  have oldBinding : (Interface.io (Actual.ops M) c cu64 off64 id).InputBinding vals initial :=
    ProgramIO.InputCells.toInputBinding cells
  have md := IOFacts.metadata (Actual.ops M) c cu64 off64 id vals dom.1.2 initial oldBinding
  have ls : runsOn (xs vals) M=l.map (Actual.job M c cu64 off64) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,Actual.job]
  have us : runsOn (ys vals) M=u.map (fun i=>(Actual.program c i).on (XorPair.kernel c.shape cu64 off64) M) := by
    rw [ue]; simp [runsOn,List.map_map,Function.comp_def]
  have safe (ids : List Program) (pr : ids.Perm (programs c)) := by
    apply grid_safe M c valid cu64 off64 bounds _ _ _ _ _ _ ids (fun i h=>pr.mem_iff.mp h) initial md
    · intro i hi; exact inb.2.1 (0 : Fin 6) (⟨i,hi⟩,()) trivial
    · intro i hi; exact inb.2.1 (1 : Fin 6) (⟨i,hi⟩,()) trivial
    · intro i hi; exact inb.2.1 (2 : Fin 6) (⟨i,hi⟩,()) trivial
    · intro hv i hi; exact inb.2.1 (3 : Fin 6) (⟨i,by omega⟩,()) hv
    · intro ht i hi; exact inb.2.1 (4 : Fin 6) (⟨i,hi⟩,()) ht
    · intro b row h col hb hr hh hc
      have rowMax : row<c.shape.maximum := lt_of_lt_of_le hr (valid.lengthBound b hb)
      have colWidth : col<c.shape.width := lt_of_lt_of_le hc valid.rotary
      exact inb.2.2.1 (0 : Fin 1) (⟨b,hb⟩,⟨row,rowMax⟩,⟨h,hh⟩,⟨col,colWidth⟩,()) hr
  have run (ids : List Program) (pr : ids.Perm (programs c)) :=
    Actual.complete M c valid cu64 off64 ids (fun i h=>pr.mem_iff.mp h)
      ((List.Perm.nodup_iff (pr.flatMap_right (programWork c))).mpr (by rw [←schedule_flat];exact schedule_nodup c)) initial md
  obtain ⟨a,ha,fa,ra⟩:=run l lp
  obtain ⟨b,hb,fb,rb⟩:=run u up
  have perm := (lp.trans up.symm).flatMap_right (programWork c)
  have same : a.mem=b.mem := by
    funext reg o
    classical
    by_cases hit : ∃ w∈l.flatMap (programWork c),Actual.writes c w reg o
    · obtain ⟨w,hw,reg,off|off⟩:=hit
      · subst reg o; rw [ra w hw Bool.false,rb w (perm.mem_iff.mp hw) Bool.false]
      · subst reg o; rw [ra w hw Bool.true,rb w (perm.mem_iff.mp hw) Bool.true]
    · rw [fa reg o (fun w hw h=>hit ⟨w,hw,h⟩),fb reg o (fun w hw h=>hit ⟨w,perm.mem_iff.mpr hw,h⟩)]
  have frame : (IO.FP.io c).Frame vals initial a := by
    intro r off outside
    apply fa
    intro w hw written
    obtain ⟨pid,_,hm⟩:=List.mem_flatMap.mp hw
    have act : c.Active w := of_decide_eq_true (List.mem_filter.mp hm).2
    have row : w.row<c.shape.maximum := lt_of_lt_of_le act.2.1 (valid.lengthBound w.batch act.1)
    have miss (second : Bool) : ¬(r=KernelAlgebra.regionName c.shape.output ∧ off=c.cell w second) := by
      have col := dim_bound c.shape w.pair act.2.2.2 second
      have width := lt_of_lt_of_le col valid.rotary
      have h := outside.1 (0 : Fin 1) (⟨w.batch,act.1⟩,⟨w.row,row⟩,⟨w.head,act.2.2.1⟩,⟨c.shape.dim w.pair second,width⟩,()) act.2.1
      change r≠(KernelAlgebra.regionName c.shape.output) ∨ off≠c.cell w second at h
      simpa only [not_and_or,Ne] using h
    rcases written.2 with low|high
    · exact miss Bool.false ⟨written.1,low⟩
    · exact miss Bool.true ⟨written.1,high⟩
  have con := schedule_congruence (Actual.job M c cu64 off64) (fun i=>(Actual.program c i).on (XorPair.kernel c.shape cu64 off64) M)
    (fun i s=>(XorPair.execution_eq M c.shape cu64 off64 ((Actual.job M c cu64 off64 i).initial s)).symm)
    (fun i s bounds=>(XorPair.safety_iff M c.shape cu64 off64 bounds ((Actual.job M c cu64 off64 i).initial s)).symm) u initial
  refine ⟨?_,?_,a,b,?_,?_,?_,frame,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact safe l lp
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [us]; exact (con.2 bounds).mp (safe u up)
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [us]; exact con.1.symm.trans hb
  · intro o j active; rw [same]; rfl
  · intro r o outside; rw [←same]; exact frame r o outside

private def witnessConfig : Config :=
  ⟨⟨1,1,1,1,2,1,1,Bool.false,Bool.false,0,Bool.false,Bool.false,Bool.false⟩,
    ⟨fun i=>i,fun _=>0⟩⟩

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessConfig).Inputs,
      IO.FP.admissible witnessConfig vals ∧ StandardInputs (IO.FP.io witnessConfig) vals ∧
      ∃ bounds s, (IO.FP.io witnessConfig).InBounds bounds vals ∧
        (IO.FP.io witnessConfig).InputCells vals s := by
  let io := IO.FP.io witnessConfig
  let vals : io.Inputs := fun i _=>defaultValue io.inputs[i].dtype
  let s : State Ext := { mem:= fun r _=>if r="cu" ∨ r="offsets" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
                         regs:=fun _ _ _=>none
                         pids:=fun _=>0
                         numPids:=fun _=>1
                         undef:=fun d _ _=>defaultValue d }
  let bounds (r : RegionName) := if r∈io.buffers then 2 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · constructor
    · constructor
      · decide
      · decide
      · decide
      · decide
      · decide
      · intro a b hab _; exact hab
      · decide
      · intro b hb
        change b<1 at hb
        have e : b=0 := by omega
        subst b
        decide
    · refine ⟨?_,?_,?_⟩
      · intro h; cases h
      · intro h; cases h
      · intro i hi; rfl
  · intro i j active; change Fin 6 at i
    fin_cases i
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · trivial
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 6 at i; fin_cases i
      · change Fin 2 × PUnit at j; rcases j with ⟨a,u⟩; fin_cases a <;> cases u <;> decide
      · change Fin 1 × PUnit at j; have e : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have e : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · cases active
      · cases active
      · change Fin 2 × PUnit at j; rcases j with ⟨a,u⟩; fin_cases a <;> cases u <;> decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × Fin 1 × Fin 2 × PUnit at j
      rcases j with ⟨a,b,c,d,u⟩
      fin_cases a <;> fin_cases b <;> fin_cases c <;> fin_cases d <;> cases u <;> decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 6 at i; fin_cases i <;> rfl

#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.RotaryTransformOps.RoundedFP
