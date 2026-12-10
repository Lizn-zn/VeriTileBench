import bench.tritonbench_g.matmul_kernel.Proofs.RoundedBackend
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.Roundings
import Mathlib.Tactic.FinCases

namespace VeriTile.Bench.Repairs.MatmulKernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource KernelScalar
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 32000

private def prog (p : Config) (pid : Program) : LaunchProgram :=
  programOf (PublicIO.invocation p Exact.back (dot Exact.back) pid)

private theorem serialized (p : Config) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (jobs p)] order) :
    ∃ ids : List Program, ids.Perm (programs p) ∧ order=ids.map (fun i => (k,prog p i)) := by
  exact serialization_mapped k (programs p) (prog p) (fun g=>(g.pids 0,g.pids 1))
    (fun i=>by cases i; rfl) order (by
      have eq : (jobs p).map (fun j=>programOf j) = (programs p).map (prog p) := by
        unfold jobs
        rw [List.map_map]
        rfl
      change Serialization [⟨k,(jobs p).map (fun j=>programOf j)⟩] order at h
      rwa [eq] at h)

private theorem invocation_run (M : Algebra Ext) (good : Good M) (p : Config) (i : Program) (s : State Ext) :
    (PublicIO.invocation p M (dot M) i).run s =
      ((prog p i).on (KernelSource.source p) M).run s := by
  change exec (adapted M) (KernelSource.source p) ((PublicIO.invocation p M (dot M) i).initial s) =
    exec M (KernelSource.source p) ((PublicIO.invocation p M (dot M) i).initial s)
  exact (whole M good p _).1
private theorem invocation_safe (M : Algebra Ext) (good : Good M) (p : Config) (i : Program) (s : State Ext) (bounds : RegionName → Nat) :
    (PublicIO.invocation p M (dot M) i).Safe bounds s ↔
      ((prog p i).on (KernelSource.source p) M).Safe bounds s := by
  change TraceSafe (adapted M) bounds (KernelSource.source p) ((PublicIO.invocation p M (dot M) i).initial s) ↔
    TraceSafe M bounds (KernelSource.source p) ((PublicIO.invocation p M (dot M) i).initial s)
  exact (whole M good p _).2 bounds

private theorem candidate_run (M : Algebra Ext) (good : Good M) (p : Config) (i : Program) (s : State Ext) :
    (PublicIO.invocation p M (dot M) i).run s =
      ((prog p i).on (remaining p) M).run s :=
  (invocation_run M good p i s).trans (Pair.kernel_equal M p _)
private theorem candidate_safe (M : Algebra Ext) (good : Good M) (p : Config) (i : Program) (s : State Ext) (bounds : RegionName → Nat) :
    (PublicIO.invocation p M (dot M) i).Safe bounds s ↔
      ((prog p i).on (remaining p) M).Safe bounds s :=
  (invocation_safe M good p i s bounds).trans (Pair.kernel_safe_equal M p bounds _)

specification equivalence (p : Config) (R : Rules) : original p ≡[R] candidate p := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original p) (candidate p) rfl Good good_rounded
  intro M good allowed xs ys hxs hys vals dom bounds inb initial cells
  let D := dot M
  have valid : p.Valid := dom.1
  obtain ⟨l,lp,le⟩ := serialized p (KernelSource.source p) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized p (remaining p) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M = l.map (fun i=>(prog p i).on (KernelSource.source p) M) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def]
  have rs : runsOn (ys vals) M = r.map (fun i=>(prog p i).on (remaining p) M) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def]
  have sl (ids : List Program) (perm : ids.Perm (programs p)) :
      ScheduleSafe bounds (ids.map (PublicIO.invocation p M D)) initial := by
    apply PublicIO.schedule_safe p M D bounds
    · intro i j hi hj
      exact inb.2.1 (0 : Fin 2) (⟨i,hi⟩,⟨j,hj⟩,()) trivial
    · intro i j hi hj
      exact inb.2.1 (1 : Fin 2) (⟨i,hi⟩,⟨j,hj⟩,()) trivial
    · intro i j hi hj
      exact inb.2.2.1 (0 : Fin 1) (⟨i,hi⟩,⟨j,hj⟩,()) trivial
    · exact fun i hi=>perm.mem_iff.mp hi
  obtain ⟨a,ranA,readA,frameA⟩ := order_correct M D p valid l initial
  obtain ⟨b,ranB,readB,frameB⟩ := order_correct M D p valid r initial
  have conA := schedule_congruence (PublicIO.invocation p M D) (fun i=>(prog p i).on (KernelSource.source p) M)
    (invocation_run M good p) (invocation_safe M good p) l initial
  have conB := schedule_congruence (PublicIO.invocation p M D) (fun i=>(prog p i).on (remaining p) M)
    (candidate_run M good p) (candidate_safe M good p) r initial
  have runA : runSchedule (l.map (PublicIO.invocation p M D)) initial = some a :=
    (PublicIO.schedule_eq p M D l initial).trans ranA
  have runB : runSchedule (r.map (PublicIO.invocation p M D)) initial = some b :=
    (PublicIO.schedule_eq p M D r initial).trans ranB
  have own (w : Work) (hw : p.Active w) : owner p w∈programs p := by
    have hm := coordinate_owner w.1 p.BM p.M valid.bm hw.1
    have hn := coordinate_owner w.2 p.BN p.N valid.bn hw.2
    simpa only [programs,owner,List.mem_product,List.mem_range] using And.intro hm.1 hn.1
  refine ⟨?_,?_,a,b,?_,?_,?_,?_,?_⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [ls]; exact (conA.2 bounds).mp (sl l lp)
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [rs]; exact (conB.2 bounds).mp (sl r rp)
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [ls]; exact conA.1.symm.trans runA
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [rs]; exact conB.1.symm.trans runB
  · intro o j active
    have hz : o = (0 : Fin 1) := Fin.eq_zero o
    subst o
    let w : Work := (j.1.val,j.2.1.val)
    have hw : p.Active w := ⟨j.1.isLt,j.2.1.isLt⟩
    have hA := readA w hw (lp.mem_iff.mpr (own w hw))
    have hB := readB w hw (rp.mem_iff.mpr (own w hw))
    change mapCell id (a.mem "C" (p.C.addr w.1 w.2)) = mapCell id (b.mem "C" (p.C.addr w.1 w.2))
    rw [hA,hB]
  · intro region offset outside
    apply frameA region offset
    by_cases other : region≠"C"
    · exact Or.inl other
    · right
      intro w hw _
      have miss := outside.1 (0 : Fin 1) (⟨w.1,hw.1⟩,⟨w.2,hw.2⟩,()) trivial
      exact miss.resolve_left (by simpa using other)
  · intro region offset outside
    apply frameB region offset
    by_cases other : region≠"C"
    · exact Or.inl other
    · right
      intro w hw _
      have miss := outside.1 (0 : Fin 1) (⟨w.1,hw.1⟩,⟨w.2,hw.2⟩,()) trivial
      exact miss.resolve_left (by simpa using other)

private def witnessConfig : Config :=
  ⟨1,1,1,1,1,8,⟨1,1,1,1,1⟩,⟨1,1,1,1,1⟩,⟨1,1,1,1,1⟩,.sync⟩
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessConfig).Inputs,
      IO.FP.admissible witnessConfig vals ∧ StandardInputs (IO.FP.io witnessConfig) vals ∧
      ∃ bounds s, (IO.FP.io witnessConfig).InBounds bounds vals ∧ (IO.FP.io witnessConfig).InputCells vals s := by
  let vals : (IO.FP.io witnessConfig).Inputs := fun i _=>defaultValue (IO.FP.io witnessConfig).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _=>Cell.mk .real (.fin 0)
      regs := fun _ _ _=>none
      pids := fun _=>0
      numPids := fun _=>1
      undef := fun d _ _=>defaultValue d }
  let bounds (reg : RegionName) := if reg∈(IO.FP.io witnessConfig).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨by decide,by decide,by decide,rfl,⟨rfl,rfl⟩,⟨rfl,rfl⟩,⟨rfl,rfl⟩,?_,?_,?_⟩
    all_goals exact ⟨by decide,by decide,Or.inl (by decide),Or.inr (Or.inr (by decide))⟩
  · intro i j active
    change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active
      change Fin 2 at i; fin_cases i <;>
        (change Fin 1 × Fin 1 × PUnit at j; have h : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide)
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × PUnit at j; have h : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 2 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.MatmulKernel.RoundedFP
