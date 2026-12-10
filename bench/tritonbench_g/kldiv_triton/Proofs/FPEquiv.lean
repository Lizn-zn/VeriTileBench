import bench.tritonbench_g.kldiv_triton.FPEquiv
import bench.tritonbench_g.kldiv_triton.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.KldivTriton.Kernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.KldivTriton.FullMath (outputCount)
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 30000
private def prog (pid : Nat) : LaunchProgram := {pids := axis0 pid}
private theorem serialized (rows : Nat) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.grid k rows] order) :
    ∃ ids : List Nat, ids.Perm (List.range rows) ∧ order=ids.map (fun i=>(k,prog i)) :=
  serialization_mapped k (List.range rows) prog (fun g=>g.pids 0) (fun i=>rfl) order h

specification equivalenceForward (rows sy st so N B : Nat) (flag : Bool) (red : Nat) (R : Rules) :
    originalForward rows sy st so N B flag red ≡[R] candidateForward rows sy st so N B flag red := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (originalForward rows sy st so N B flag red)
    (candidateForward rows sy st so N B flag red) rfl (fun M=>M.compareEq (some .fp32) .real=some Ext.eq)
  · intro r plans; rfl
  intro M good allowed xs ys hxs hys vals dom bounds bounded initial cells
  let m : Tile.Model Ext := ⟨M,Ext.eq,good⟩
  obtain ⟨l,lp,le⟩ := serialized rows (forwardSource sy st so N B flag red) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized rows (forwardCandidateSource sy st so N B flag red) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (IO.launch m (forwardSource sy st so N B flag red)) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,LaunchProgram.on,IO.launch,m]
    intro i hi; rfl
  have rs : runsOn (ys vals) M=r.map (IO.launch m (forwardCandidateSource sy st so N B flag red)) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,LaunchProgram.on,IO.launch,m]
    intro i hi; rfl
  have il : (IO.forward m rows sy st so N B flag red l).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (IO.forward m rows sy st so N B flag red r).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨sl,a,ha,va,fa⟩ := PublicIO.forward m rows sy st so N B flag red dom.1.1 dom.1.2 l lp
    (KernelInputs.forwardValue m N B flag red) (fun _ _ _=>rfl) vals trivial bounds bounded initial il
  obtain ⟨sr,b,hb,vb,fb⟩ := PublicIO.forward m rows sy st so N B flag red dom.1.1 dom.1.2 r rp
    (KernelInputs.forwardValue m N B flag red) (fun _ _ _=>rfl) vals trivial bounds bounded initial ir
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]
    exact ProgramPair.schedule_safe m _ _ (SourcePair.forward_run m.alg sy st so N B flag red)
      (SourcePair.forward_safe m.alg sy st so N B flag red) r bounds initial sr
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]
    exact (ProgramPair.schedule_run m _ _ (SourcePair.forward_run m.alg sy st so N B flag red) r initial).trans hb
  · intro o j active
    change Fin 1 at o; fin_cases o
    exact (va (0 : Fin 1) j active).trans (vb (0 : Fin 1) j active).symm

specification equivalenceBackward (rows sy st so N B : Nat) (flag : Bool) (red : Nat) (R : Rules) :
    originalBackward rows sy st so N B flag red ≡[R] candidateBackward rows sy st so N B flag red := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (originalBackward rows sy st so N B flag red)
    (candidateBackward rows sy st so N B flag red) rfl (fun M=>M.compareEq (some .fp32) .real=some Ext.eq)
  · intro r plans; rfl
  intro M good allowed xs ys hxs hys vals dom bounds bounded initial cells
  let m : Tile.Model Ext := ⟨M,Ext.eq,good⟩
  obtain ⟨l,lp,le⟩ := serialized rows (backwardSource so st N B flag) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized rows (backwardCandidateSource so st N B flag) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (IO.launch m (backwardSource so st N B flag)) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,LaunchProgram.on,IO.launch,m]
    intro i hi; rfl
  have rs : runsOn (ys vals) M=r.map (IO.launch m (backwardCandidateSource so st N B flag)) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,LaunchProgram.on,IO.launch,m]
    intro i hi; rfl
  have il : (IO.backward m rows so st N B flag l).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (IO.backward m rows so st N B flag r).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨sl,a,ha,va,fa⟩ := PublicIO.backward m rows so st N B flag dom.1.1 dom.1.2 l lp
    (fun v=>Tile.gradient m flag (m.alg.fp32Load v)) (fun _=>rfl) vals trivial bounds bounded initial il
  obtain ⟨sr,b,hb,vb,fb⟩ := PublicIO.backward m rows so st N B flag dom.1.1 dom.1.2 r rp
    (fun v=>Tile.gradient m flag (m.alg.fp32Load v)) (fun _=>rfl) vals trivial bounds bounded initial ir
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]
    exact ProgramPair.schedule_safe m _ _ (SourcePair.backward_run m.alg so st N B flag)
      (SourcePair.backward_safe m.alg so st N B flag) r bounds initial sr
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]
    exact (ProgramPair.schedule_run m _ _ (SourcePair.backward_run m.alg so st N B flag) r initial).trans hb
  · intro o j active
    change Fin 1 at o; fin_cases o
    exact (va (0 : Fin 1) j active).trans (vb (0 : Fin 1) j active).symm

theorem legal_inputs (pass : Pass) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io 1 1 1 1 1 1 0 pass).Inputs,
      IO.FP.admissible 1 1 1 1 1 1 0 pass vals ∧ StandardInputs (IO.FP.io 1 1 1 1 1 1 0 pass) vals ∧
      ∃ bounds s, (IO.FP.io 1 1 1 1 1 1 0 pass).InBounds bounds vals ∧ (IO.FP.io 1 1 1 1 1 1 0 pass).InputCells vals s := by
  classical
  let vals : (IO.FP.io 1 1 1 1 1 1 0 pass).Inputs := fun i _=>defaultValue (IO.FP.io 1 1 1 1 1 1 0 pass).inputs[i].dtype
  let s : State Ext :=
    {mem := fun _ _=>Cell.mk .real (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈(IO.FP.io 1 1 1 1 1 1 0 pass).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨Nat.one_pos,?_⟩
    cases pass <;> change Function.Injective (@IO.rowAddress 1 1 1) <;> intro x y _ <;> exact Subsingleton.elim _ _
  · intro i j _
    cases pass
    · change Fin 2 at i; fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
    · change Fin 1 at i; fin_cases i; exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j _
      cases pass
      · change Fin 2 at i; fin_cases i <;> change Fin 1 × Fin 1 × PUnit at j <;> have eq : j=(0,0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
      · change Fin 1 at i; fin_cases i; change Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j _
      cases pass <;> change Fin 1 at i <;> fin_cases i <;> change Fin 1 × Fin 1 × PUnit at j <;> have eq : j=(0,0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
    · intro i; cases pass <;> exact i.elim0
  · intro i j _
    cases pass
    · change Fin 2 at i; fin_cases i <;> rfl
    · change Fin 1 at i; fin_cases i; rfl
#axiomsClean equivalenceForward
#axiomsClean equivalenceBackward
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.KldivTriton.Kernel.RoundedFP
