import bench.tritonbench_g.cache_transform_triton.FPEquiv
import bench.tritonbench_g.cache_transform_triton.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.CacheTransform.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 100000
private theorem tile_selected (p : Parameters) (start : p.start=0) (block : p.block=256) (k : Nat) (hk : k<gridLimit) : tileParameters p k=p := by
  have sel : chunkStart k=0 := by rw [chunkStart_eq,Nat.div_eq_of_lt hk]; simp
  cases p <;> simp_all only [tileParameters]
private theorem tile_position (s : State Ext) (k : Nat) (hk : k<gridLimit) : tileState s k=KernelSource.positioned s k := by
  have sel : localPid k=k := by rw [localPid_eq,Nat.mod_eq_of_lt hk]
  simp [tileState,KernelSource.positioned,sel]
private theorem job_run (M : Algebra Ext) (p : Parameters) (start : p.start=0) (block : p.block=256) (k : Nat) (hk : k<gridLimit) (s : State Ext) :
    (job M p k).run s=some (tile M p k s) := by
  have h := tile_success M p k s
  rw [tile_selected p start block k hk,tile_position s k hk] at h
  exact h
private theorem step_input (M : Algebra Ext) (p : Parameters) (s : State Ext) (n capacity : Nat) (rows cache : Nat → Nat)
    (h : GatherInput p s n capacity rows cache) (k : Nat) : GatherInput p (tile M p k s) n capacity rows cache := by
  refine {h with table:=?_,payload:=?_}
  · intro q hq; rw [tile_frame M p k s p.rows q (Or.inl h.distinctRows)]; exact h.table q hq
  · intro q hq; rw [tile_frame M p k s p.cache q (Or.inl h.distinctCache)]; exact h.payload q hq
private theorem grid_result (M : Algebra Ext) (p : Parameters) (start : p.start=0) (block : p.block=256) (grid : blocks p.count≤gridLimit)
    (n capacity : Nat) (rows cache : Nat → Nat) (bounds : RegionName → Nat)
    (caps : 0<p.count → n≤bounds p.rows ∧ capacity*p.rowBytes≤bounds p.cache ∧ p.count≤bounds p.output)
    (order : List Nat) (members : ∀ k∈order,k<blocks p.count) (s : State Ext)
    (input : 0<p.count → GatherInput p s n capacity rows cache) :
    ScheduleSafe bounds (order.map (PairIO.originalJob M p)) s ∧
      ∃ t, runSchedule (order.map (PairIO.originalJob M p)) s=some t ∧
      (∀ o, o<p.count → o/256∈order → t.mem p.output o=Cell.mk .nat (byteTarget p rows cache o)) ∧
      (∀ r o, (r≠p.output ∨ o≥p.count ∨ o/256∉order) → t.mem r o=s.mem r o) := by
  induction order generalizing s with
  | nil => exact ⟨trivial,s,rfl,by simp,fun _ _ _=>rfl⟩
  | cons k ks ih =>
    have hk := members k (by simp)
    have positive : 0<p.count := lt_of_le_of_lt (Nat.zero_le _) (block_base_bound p.count k hk)
    have ran := job_run M p start block k (by omega) s
    obtain ⟨st,t,hr,vals,fr⟩ := ih (fun x hx=>members x (by simp [hx])) (tile M p k s) (fun pos=>step_input M p s n capacity rows cache (input pos) k)
    refine ⟨?_,t,?_,?_,?_⟩
    · constructor
      · have h : GatherInput p (KernelSource.positioned s k) n capacity rows cache := by
          refine {input positive with table:=?_,payload:=?_}
          · exact (input positive).table
          · exact (input positive).payload
        exact access_safe_of_input M p _ n capacity rows cache h positive bounds (caps positive).1 (caps positive).2.1 (caps positive).2.2
      · intro next hn
        have eq : next=tile M p k s := Option.some.inj (hn.symm.trans ran)
        subst next; exact st
    · simp only [List.map_cons,runSchedule]; change ((job M p k).run s).bind _=some t; rw [ran]; exact hr
    · intro o ho hm
      by_cases hin : o/256∈ks
      · exact vals o ho hin
      · have owner : o/256=k := (List.mem_cons.mp hm).resolve_right hin
        rw [fr p.output o (Or.inr (Or.inr hin))]
        exact tile_readback M p k s n capacity rows cache (input positive) o ho owner
    · intro r o miss
      have mt : r≠p.output ∨ o≥p.count ∨ o/256∉ks := miss.imp_right (Or.imp_right fun h hk=>h (List.mem_cons_of_mem _ hk))
      have mk : r≠p.output ∨ o≥p.count ∨ o/256≠k := miss.imp_right (Or.imp_right fun h eq=>h (List.mem_cons.mpr (Or.inl eq)))
      exact (fr r o mt).trans (tile_frame M p k s r o mk)
private def prog (p : Parameters) (k : Nat) : LaunchProgram := programOf (job Exact.back p k)
private theorem serialized (p : Parameters) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (jobs Exact.back p (blocks p.count))] order) :
    ∃ ids : List Nat, ids.Perm (List.range (blocks p.count)) ∧ order=ids.map (fun i => (k,prog p i)) := by
  exact serialization_mapped k (List.range (blocks p.count)) (prog p) (fun g=>g.pids 0) (fun i=>by simp [prog,programOf,job]) order
    (by simpa [KernelLaunch.ofJobs,jobs,prog,List.map_map] using h)

specification equivalence (p : Parameters) (n capacity : Nat) (R : Rules) : original p n capacity ≡[R] candidate p n capacity := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original p n capacity) (candidate p n capacity) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized p (source p) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized p (quotientRemainder p) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (PairIO.originalJob M p) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PairIO.originalJob,job]
  have rs : runsOn (ys vals) M=r.map (PairIO.candidateJob M p) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PairIO.candidateJob,job]
  have adm : CacheIO.Domain M p n capacity vals := dom.1.2.2.2
  have input := IOProof.inputs M p n capacity vals adm initial cells
  have caps := IOProof.capacities M p n capacity vals bounds bounded
  obtain ⟨sl,a,ha,va,fa⟩ := grid_result M p dom.1.1 dom.1.2.1 dom.1.2.2.1 n capacity _ _ bounds caps l (fun _ h=>List.mem_range.mp (lp.subset h)) initial input
  obtain ⟨sr,b,hb,vb,fb⟩ := grid_result M p dom.1.1 dom.1.2.1 dom.1.2.2.1 n capacity _ _ bounds caps r (fun _ h=>List.mem_range.mp (rp.subset h)) initial input
  have frame (t : State Ext) (order : List Nat) (h : ∀ reg o, (reg≠p.output ∨ o≥p.count ∨ o/256∉order) → t.mem reg o=initial.mem reg o) : (IO.FP.io p n capacity).Frame vals initial t := by
    intro reg off outside
    apply h
    by_cases eq : reg=p.output
    · right; left
      by_contra hn
      have lt : off<p.count := by omega
      have impossible := outside.1 (0 : Fin 1) (⟨off,lt⟩,()) trivial
      change reg≠p.output ∨ off≠off*1+0 at impossible
      simpa [eq] using impossible
    · exact Or.inl eq
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a l fa,frame b r fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact (PairIO.schedule_safe M p r bounds initial).mp sr
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]; exact (PairIO.schedule_run M p r initial).symm.trans hb
  · intro o j _; change Fin 1 at o; fin_cases o
    change mapCell id (a.mem p.output (j.1.val*1+0)) = mapCell id (b.mem p.output (j.1.val*1+0))
    simp only [Nat.mul_one,Nat.add_zero]
    have own : j.1.val/256<blocks p.count := by unfold blocks; have := j.1.isLt; omega
    rw [va _ j.1.isLt (lp.mem_iff.mpr (List.mem_range.mpr own)),vb _ j.1.isLt (rp.mem_iff.mpr (List.mem_range.mpr own))]

private def witnessParameters : Parameters := ⟨"Cache","Rows","Out",1,1,0,256⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessParameters 1 1).Inputs,
      IO.FP.admissible witnessParameters 1 1 vals ∧ StandardInputs (IO.FP.io witnessParameters 1 1) vals ∧
      ∃ bounds s, (IO.FP.io witnessParameters 1 1).InBounds bounds vals ∧ (IO.FP.io witnessParameters 1 1).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessParameters 1 1).Inputs := fun i _ => defaultValue (IO.FP.io witnessParameters 1 1).inputs[i].dtype
  let s : State Ext :=
    { mem := fun r _ => if r="Rows" then Cell.mk .int 0 else Cell.mk .nat 0
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessParameters 1 1).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨rfl,rfl,by decide,?_⟩
    intro _
    refine ⟨rfl,by decide,by decide,by decide,by decide,?_,?_⟩
    · intro o ho
      change o<1 at ho
      have eq : o=0 := by omega
      subst o
      decide
    · intro q hq
      have eq : q=0 := by omega
      subst q
      decide
  · intro i j _; change Fin 2 at i; fin_cases i <;> trivial
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 2 at i; fin_cases i <;> change Fin 1 × PUnit at j <;> have eq : j=(0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.CacheTransform.RoundedFP
