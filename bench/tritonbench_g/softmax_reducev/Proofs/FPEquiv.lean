import bench.tritonbench_g.softmax_reducev.FPEquiv
import bench.tritonbench_g.softmax_reducev.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
private def prog (c : Host.Call) (j : Host.Job) : LaunchProgram := programOf (PublicIO.invocation Exact.back c j)
private theorem serialized (c : Host.Call) (k : ComputeKernel) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (jobs c)] order) :
    ∃ ids : List Host.Job, ids.Perm (Host.workset c) ∧ order=ids.map (fun i => (k,prog c i)) := by
  exact serialization_mapped k (Host.workset c) (prog c) (fun g => ⟨g.pids 0,g.pids 1⟩)
    (fun i => by cases i; simp [prog,programOf,PublicIO.invocation]) order
    (by simpa [KernelLaunch.ofJobs,jobs,prog,List.map_map] using h)

specification equivalence (c : Host.Call) (counts : Fin c.batch → Nat) (R : Rules) : original c counts ≡[R] candidate c counts := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original c counts) (candidate c counts) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized c (FPValue.source (Host.parameters c)) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized c (EarlyAddress.source (Host.parameters c)) (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (PublicIO.invocation M c) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,PublicIO.invocation]
  have rs : runsOn (ys vals) M=r.map (AddressIO.invocation M c) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,AddressIO.invocation,PublicIO.invocation]
  let obs : Fin c.batch → Fin c.heads → Fin c.dimensions → Ext → Ext := fun _ _ _ => id
  have il : (PublicIO.sourceIO (fun _=>M) id c obs counts l).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (PublicIO.sourceIO (fun _=>M) id c obs counts r).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨sl,a,ha,va,fa⟩ := PublicIO.ordered_implements (fun _=>M) id c obs counts l lp vals dom.1 bounds bounded initial il
  obtain ⟨sr,b,hb,vb,fb⟩ := PublicIO.ordered_implements (fun _=>M) id c obs counts r rp vals dom.1 bounds bounded initial ir
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact (AddressIO.schedule_safe (fun _=>M) c r bounds initial).mpr sr
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]; exact (AddressIO.schedule_run (fun _=>M) c r initial).trans hb
  · intro o j active; change Fin 1 at o; fin_cases o; exact (va (0 : Fin 1) j active).trans (vb (0 : Fin 1) j active).symm

private def witnessCall : Host.Call := ⟨1,1,1,1,1,1⟩
private def counts : Fin witnessCall.batch → Nat := fun _ => 0
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessCall counts).Inputs,
      IO.FP.admissible witnessCall counts vals ∧ StandardInputs (IO.FP.io witnessCall counts) vals ∧
      ∃ bounds s, (IO.FP.io witnessCall counts).InBounds bounds vals ∧ (IO.FP.io witnessCall counts).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessCall counts).Inputs := fun i _ => defaultValue (IO.FP.io witnessCall counts).inputs[i].dtype
  let s : State Ext :=
    { mem := fun r _ => if r="Lengths" ∨ r="Starts" ∨ r="Locations" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessCall counts).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · exact ⟨fun _ _=>rfl, fun _ _=>by exact Int.le_refl 0⟩
  · intro i j h; change Fin 5 at i; fin_cases i
    · trivial
    · trivial
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j h; change Fin 5 at i; fin_cases i
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · exact False.elim (Nat.not_lt_zero _ h.2)
      · exact False.elim (Nat.not_lt_zero _ h)
      · exact False.elim (Nat.not_lt_zero _ h)
    · intro i j _; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 5 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.SoftmaxReduceVNegInfChecked.RoundedFP
