import bench.tritonbench_g.layer_norm_liger.FPEquiv
import bench.tritonbench_g.layer_norm_liger.Proofs.RoundedBackend
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.LayerNormLiger.Kernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt LayerIO
open VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages (SumPrimitive)
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000

specification equivalenceForward (p : Forward.Parameters) (q : Backward.Parameters) (pid : Nat) (R : Rules) :
    originalForward p q pid ≡[R] candidateForward p q pid := by
  apply RoundedKernelPair.of_one_program R.assumptions (originalForward p q pid) (candidateForward p q pid) rfl rfl rfl
  intro M allowed vals dom bounds inb initial cells
  let S := actualSum M
  have old := ProgramPair.forward M S p pid vals trivial bounds inb initial (ProgramIO.InputCells.toInputBinding cells)
  obtain ⟨sl,sr,a,b,ha,hb,same,fa,fb⟩ := old
  let g := programOf (fInvocation Exact.back (actualSum Exact.back) p pid)
  refine ⟨?_,?_,a,b,?_,?_,same,fa,fb⟩
  · change ScheduleSafe bounds [g.on (Forward.kernel p) M] initial
    rw [scheduleSafe_singleton]
    change TraceSafe M bounds (Forward.kernel p) ((fInvocation M S p pid).initial initial)
    exact (f_safe M p _ bounds).mp ((scheduleSafe_singleton _ _ _).mp sl)
  · change ScheduleSafe bounds [g.on (Forward.candidateKernel p) M] initial
    rw [scheduleSafe_singleton]
    change TraceSafe M bounds (Forward.candidateKernel p) ((fCandidateInvocation M S p pid).initial initial)
    exact (fc_safe M p _ bounds).mp ((scheduleSafe_singleton _ _ _).mp sr)
  · change runSchedule [g.on (Forward.kernel p) M] initial=some a
    rw [runSchedule_singleton]
    change FP.Structural.exec M (Forward.kernel p) ((fInvocation M S p pid).initial initial)=some a
    rw [← f_run M p _]
    exact (runSchedule_singleton _ _).symm.trans ha
  · change runSchedule [g.on (Forward.candidateKernel p) M] initial=some b
    rw [runSchedule_singleton]
    change FP.Structural.exec M (Forward.candidateKernel p) ((fCandidateInvocation M S p pid).initial initial)=some b
    rw [← fc_run M p _]
    exact (runSchedule_singleton _ _).symm.trans hb

specification equivalenceBackward (p : Forward.Parameters) (q : Backward.Parameters) (pid : Nat) (R : Rules) :
    originalBackward p q pid ≡[R] candidateBackward p q pid := by
  apply RoundedKernelPair.of_one_program R.assumptions (originalBackward p q pid) (candidateBackward p q pid) rfl rfl rfl
  intro M allowed vals dom bounds inb initial cells
  let S := actualSum M
  have old := ProgramPair.backward M S q pid vals trivial bounds inb initial (ProgramIO.InputCells.toInputBinding cells)
  obtain ⟨sl,sr,a,b,ha,hb,same,fa,fb⟩ := old
  let g := programOf (bInvocation Exact.back (actualSum Exact.back) q pid)
  refine ⟨?_,?_,a,b,?_,?_,same,fa,fb⟩
  · change ScheduleSafe bounds [g.on (Backward.kernel q) M] initial
    rw [scheduleSafe_singleton]
    change TraceSafe M bounds (Backward.kernel q) ((bInvocation M S q pid).initial initial)
    exact ((b_whole M q _).2 bounds).mp ((scheduleSafe_singleton _ _ _).mp sl)
  · change ScheduleSafe bounds [g.on (Backward.candidateKernel q) M] initial
    rw [scheduleSafe_singleton]
    change TraceSafe M bounds (Backward.candidateKernel q) ((bCandidateInvocation M S q pid).initial initial)
    exact ((bc_whole M q _).2 bounds).mp ((scheduleSafe_singleton _ _ _).mp sr)
  · change runSchedule [g.on (Backward.kernel q) M] initial=some a
    rw [runSchedule_singleton]
    change FP.Structural.exec M (Backward.kernel q) ((bInvocation M S q pid).initial initial)=some a
    rw [← (b_whole M q _).1]
    exact (runSchedule_singleton _ _).symm.trans ha
  · change runSchedule [g.on (Backward.candidateKernel q) M] initial=some b
    rw [runSchedule_singleton]
    change FP.Structural.exec M (Backward.candidateKernel q) ((bCandidateInvocation M S q pid).initial initial)=some b
    rw [← (bc_whole M q _).1]
    exact (runSchedule_singleton _ _).symm.trans hb

private def witnessForward : Forward.Parameters := ⟨"Y","X","W","B","Mean","Rstd",1,1,1,1,1,1,1,1,1/1000⟩
private def witnessBackward : Backward.Parameters := ⟨"X","W","Mean","Rstd","DX","DW","DB","DY",1,1,1,1,1,1,1,1,1⟩
theorem legal_inputs_forward :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessForward witnessBackward 0 Bool.false).Inputs,
      IO.FP.admissible witnessForward witnessBackward 0 Bool.false vals ∧ StandardInputs (IO.FP.io witnessForward witnessBackward 0 Bool.false) vals ∧
      ∃ bounds s, (IO.FP.io witnessForward witnessBackward 0 Bool.false).InBounds bounds vals ∧
        (IO.FP.io witnessForward witnessBackward 0 Bool.false).InputCells vals s := by
  let io := IO.FP.io witnessForward witnessBackward 0 Bool.false
  let vals : io.Inputs := fun i _ => defaultValue io.inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _=>Cell.mk .real (.fin 0)
      regs := fun _ _ _=>none
      pids := fun _=>0
      numPids := fun _=>1
      undef := fun d _ _=>defaultValue d }
  let bounds : RegionName→Nat := fun r=>if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j active; change Fin 3 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 3 at i
      fin_cases i
      · change Fin 1 × PUnit at j; have h : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have h : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have h : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 3 at i
      fin_cases i
      · change Fin 1 × PUnit at j; have h : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change PUnit at j; cases j; decide
      · change PUnit at j; cases j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 3 at i; fin_cases i <;> rfl
theorem legal_inputs_backward :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessForward witnessBackward 0 Bool.true).Inputs,
      IO.FP.admissible witnessForward witnessBackward 0 Bool.true vals ∧ StandardInputs (IO.FP.io witnessForward witnessBackward 0 Bool.true) vals ∧
      ∃ bounds s, (IO.FP.io witnessForward witnessBackward 0 Bool.true).InBounds bounds vals ∧
        (IO.FP.io witnessForward witnessBackward 0 Bool.true).InputCells vals s := by
  let io := IO.FP.io witnessForward witnessBackward 0 Bool.true
  let vals : io.Inputs := fun i _ => defaultValue io.inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _=>Cell.mk .real (.fin 0)
      regs := fun _ _ _=>none
      pids := fun _=>0
      numPids := fun _=>1
      undef := fun d _ _=>defaultValue d }
  let bounds : RegionName→Nat := fun r=>if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j active; change Fin 5 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 5 at i
      fin_cases i
      · change Fin 1 × Fin 1 × PUnit at j; have h : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have h : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × Fin 1 × PUnit at j; have h : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have h : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have h : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 3 at i
      fin_cases i
      · change Fin 1 × Fin 1 × PUnit at j; have h : j=(0,0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have h : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have h : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 5 at i; fin_cases i <;> rfl
#axiomsClean equivalenceForward
#axiomsClean equivalenceBackward
#axiomsClean legal_inputs_forward
#axiomsClean legal_inputs_backward
end
end VeriTile.Bench.Repairs.LayerNormLiger.Kernel.RoundedFP
