import bench.tritonbench_g.matmul_dequant_int4.FPEquiv
import bench.tritonbench_g.matmul_dequant_int4.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.MatmulDequantInt4GridYChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt PublicIO
open VeriTile.Bench.Repairs.IntScaledMatmul.Revision001
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6500000
set_option maxRecDepth 30000
private def prog (f : Source.Profile) (p : Source.Parameters) (pid : Nat) : LaunchProgram := programOf (invocation f Exact.back p pid)
private theorem serialized (f : Source.Profile) (p : Source.Parameters) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (jobs f p)] order) :
    ∃ ids : List Nat, ids.Perm (List.range (KernelGrid.count p)) ∧ order=ids.map (fun i=>(k,prog f p i)) := by
  exact serialization_mapped k (List.range (KernelGrid.count p)) (prog f p)
    (fun g=>g.pids 0*(MatmulDequantInt4.ceil p.columns p.blockColumns)+g.pids 1)
    (fun i=>by simpa [prog,programOf,invocation,Nat.mul_comm] using Nat.div_add_mod i (MatmulDequantInt4.ceil p.columns p.blockColumns))
    order (by simpa [KernelLaunch.ofJobs,jobs,prog,List.map_map] using h)

private theorem ordered (f : Source.Profile) (M : Algebra Ext) (p : Source.Parameters) (h : KernelGrid.Valid p)
    (ids : List Nat) (perm : ids.Perm (List.range (KernelGrid.count p))) (initial : State Ext) :
    ∃ final,GridExecution.sequence (KernelGrid.one f M p) ids initial=some final ∧
      GridExecution.Post p.output (KernelGrid.address p) (fun x=>Source.cell f (KernelGrid.result f M p initial x))
        (fun _=>True) initial final := by
  obtain ⟨final,executed,values,frame⟩ := GridExecution.compose p.output (KernelGrid.address p)
    (KernelGrid.address_injective p) (fun x=>Source.cell f (KernelGrid.result f M p initial x)) (KernelGrid.owns p)
    (KernelGrid.one f M p) initial (KernelGrid.count p)
    (fun pid _ current hout=>KernelGrid.single f M p h initial current hout pid)
    ids (fun pid hp=>List.mem_range.mp (perm.mem_iff.mp hp)) initial (fun _ _ _=>rfl)
  refine ⟨final,executed,?_,fun r o ho=>frame r o (ho.imp id (fun ho x _=>ho x trivial))⟩
  intro x _
  obtain ⟨pid,hpid,own⟩ := KernelGrid.covers p h x
  exact values x ⟨pid,perm.mem_iff.mpr hpid,own⟩

private theorem safe (f : Source.Profile) (M : Algebra Ext) (p : Source.Parameters) (valid : KernelGrid.Valid p)
    (ids : List Nat) (xs : Inputs Ext f p) (bounds : RegionName → Nat)
    (bounded : (dequantIO f M p).InBounds bounds xs) (s : State Ext) :
    ScheduleSafe bounds (ids.map (invocation f M p)) s := by
  induction ids generalizing s with
  | nil => trivial
  | cons pid ids ih =>
    refine ⟨?_,fun t _=>ih t⟩
    apply Source.trace_safe f M p (KernelGrid.atProgram p pid s) bounds
    · intro i active
      exact bounded.2.1 (0 : Fin 3)
        (⟨Source.row p (KernelGrid.atProgram p pid s) i,active.1⟩,
         ⟨Source.column p (KernelGrid.atProgram p pid s) i,active.2⟩,PUnit.unit) trivial
    · intro i active
      exact bounded.2.1 (1 : Fin 3)
        (⟨Source.row p (KernelGrid.atProgram p pid s) i,active.1⟩,
         ⟨Source.column p (KernelGrid.atProgram p pid s) i,active.2⟩,PUnit.unit) trivial
    · intro i active
      exact bounded.2.1 (2 : Fin 3)
        (⟨Source.row p (KernelGrid.atProgram p pid s) i,active.1⟩,
         ⟨Source.column p (KernelGrid.atProgram p pid s) i,active.2⟩,PUnit.unit) trivial
    · intro i active
      have h := bounded.2.2.1 (0 : Fin 1)
        (⟨Source.row p (KernelGrid.atProgram p pid s) i,active.1⟩,
         ⟨Source.column p (KernelGrid.atProgram p pid s) i,active.2⟩,PUnit.unit) trivial
      simpa [Source.outputOffset,valid.outputRow,valid.outputColumn] using h

specification equivalence (f : Source.Profile) (p : Source.Parameters) (R : Rules) : original f p ≡[R] candidate f p := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original f p) (candidate f p) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized f p (Source.source f p) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized f p (unitSource f p) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (invocation f M p) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,invocation]
  have rs : runsOn (ys vals) M=r.map (unitInvocation f M p) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,invocation,unitInvocation]
  obtain ⟨a,ha,va,fa⟩ := ordered f M p dom.1 l lp initial
  obtain ⟨b,hb,vb,fb⟩ := ordered f M p dom.1 r rp initial
  have frame (t : State Ext) (h : ∀ region off,(region≠p.output ∨ ∀ x : KernelGrid.Coordinate p, True → off≠KernelGrid.address p x) → t.mem region off=initial.mem region off) :
      (IO.FP.io f p).Frame vals initial t := by
    intro r off outside; apply h
    by_cases different : r≠p.output
    · exact Or.inl different
    · right
      intro x _
      exact (outside.1 (0 : Fin 1) (x.1,x.2,()) trivial).resolve_left different
  refine ⟨?_,?_,a,b,?_,?_,?_,frame a fa,frame b fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact safe f M p dom.1 l vals bounds bounded initial
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]
    exact (UnitStrideEquivalence.schedule_safety f M p dom.1.outputColumn r bounds initial).mp (safe f M p dom.1 r vals bounds bounded initial)
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls,PublicIO.schedule_run]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs,←UnitStrideEquivalence.schedule_execution f M p dom.1.outputColumn,PublicIO.schedule_run]; exact hb
  · intro o j active
    change Fin 1 at o; fin_cases o
    change mapCell id (a.mem p.output (KernelGrid.address p (j.1,j.2.1)))=mapCell id (b.mem p.output (KernelGrid.address p (j.1,j.2.1)))
    rw [va (j.1,j.2.1) trivial,vb (j.1,j.2.1) trivial]

private def witnessP : Source.Parameters := ⟨"W","S","Z","O",1,1,1,1,1,1,1,1,1,1,1,1,1⟩
theorem legal_inputs (f : Source.Profile) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io f witnessP).Inputs,
      IO.FP.admissible f witnessP vals ∧ StandardInputs (IO.FP.io f witnessP) vals ∧
      ∃ bounds s, (IO.FP.io f witnessP).InBounds bounds vals ∧ (IO.FP.io f witnessP).InputCells vals s := by
  classical
  let vals : (IO.FP.io f witnessP).Inputs := fun i _=>defaultValue (IO.FP.io f witnessP).inputs[i].dtype
  let s : State Ext :=
    {mem := fun r _=>if r="W" ∨ r="Z" then Cell.mk .int 0 else
        match f with | .half=>Cell.mk .fp16 (.fin 0) | .single=>Cell.mk .fp32 (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈(IO.FP.io f witnessP).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · exact ⟨Nat.one_pos,Nat.one_pos,rfl,rfl,by decide,by decide,by decide⟩
  · intro i j _
    change Fin 3 at i; fin_cases i
    · trivial
    · trivial
    · cases f <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j _; change Fin 3 at i; fin_cases i <;> change Fin 1 × Fin 1 × PUnit at j <;> have eq : j=(0,0,()) := Subsingleton.elim _ _ <;> subst j <;> cases f <;> decide
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; cases f <;> decide
    · intro i; exact i.elim0
  · intro i j _
    change Fin 3 at i; fin_cases i <;> change Fin 1 × Fin 1 × PUnit at j <;> have eq : j=(0,0,()) := Subsingleton.elim _ _ <;> subst j <;> cases f <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.MatmulDequantInt4GridYChecked.RoundedFP
