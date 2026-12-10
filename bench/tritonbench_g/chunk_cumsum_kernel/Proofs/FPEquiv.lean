import bench.tritonbench_g.chunk_cumsum_kernel.FPEquiv
import bench.tritonbench_g.chunk_cumsum_kernel.Proofs.RoundedPair
import bench.tritonbench_g.chunk_cumsum_kernel.Proofs.RoundedSafety

/-! The publicly registered single-program scalar cumsum problem, preserving all configurations and all allowed states. -/

namespace VeriTile.Bench.Repairs.ChunkCumsumKernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
private def program (pid : Nat) : LaunchProgram := {pids:=axis0 pid}

specification equivalence (input output : RegionName) (T : Nat) (cfg : Config) (pid : Nat) (R : Rules) :
    original input output T cfg pid ≡[R] candidate input output T cfg pid := by
  apply RoundedKernelPair.of_one_program_on R.assumptions
    (original input output T cfg pid) (candidate input output T cfg pid) rfl
    (gp:=program pid) (gq:=program pid) rfl rfl Actual.Good Actual.good_rounded
  intro M good allowed vals dom bounds bounded initial cells
  obtain ⟨ops,hops,hcomm⟩ := good
  subst M
  let s := ((program pid).on (chunk_global_cumsum_scalar_kernel_repairedKernel .fp32 .fp32 input output T cfg.block) ops.algebra).initial initial
  have hi : ∀ j, j<T → s.pids 0*T+j<bounds input := by
    intro j hj
    exact bounded.2.1 (0:Fin 1) (⟨j,hj⟩,()) trivial
  have ho : ∀ j, j<T → s.pids 0*T+j<bounds output := by
    intro j hj
    exact bounded.2.2.1 (0:Fin 1) (⟨j,hj⟩,()) trivial
  obtain ⟨final,ran,oldFrame⟩:=Actual.complete ops input output T cfg.block s
  have frame : (IO.FP.io input output T pid).Frame vals initial final := by
    intro reg off outside
    apply oldFrame
    by_cases same : reg=output
    · right; intro j hj
      exact (outside.1 (0:Fin 1) (⟨j,hj⟩,()) trivial).resolve_left (fun h=>h same)
    · exact Or.inl same
  refine ⟨?_,?_,final,final,?_,?_,?_,frame,frame⟩
  · change ScheduleSafe bounds [(program pid).on (chunk_global_cumsum_scalar_kernel_repairedKernel .fp32 .fp32 input output T cfg.block) ops.algebra] initial
    rw [scheduleSafe_singleton]
    exact ActualSafety.trace_safe ops Bool.false input output T cfg.block bounds s hi ho
  · change ScheduleSafe bounds [(program pid).on (chunk_global_cumsum_scalar_kernel_sum_leftKernel .fp32 .fp32 input output T cfg.block) ops.algebra] initial
    rw [scheduleSafe_singleton]
    exact ActualSafety.trace_safe ops Bool.true input output T cfg.block bounds s hi ho
  · change runSchedule [(program pid).on (chunk_global_cumsum_scalar_kernel_repairedKernel .fp32 .fp32 input output T cfg.block) ops.algebra] initial=some final
    rw [runSchedule_singleton]; exact ran
  · change runSchedule [(program pid).on (chunk_global_cumsum_scalar_kernel_sum_leftKernel .fp32 .fp32 input output T cfg.block) ops.algebra] initial=some final
    rw [runSchedule_singleton]
    exact (Actual.execution_eq ops hcomm input output T cfg.block s).symm.trans ran
  · intro o j active; rfl

theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io "X" "Y" 1 0).Inputs,
      IO.FP.admissible "X" "Y" 1 0 vals ∧ StandardInputs (IO.FP.io "X" "Y" 1 0) vals ∧
      ∃ bounds s,(IO.FP.io "X" "Y" 1 0).InBounds bounds vals ∧
        (IO.FP.io "X" "Y" 1 0).InputCells vals s := by
  let io := IO.FP.io "X" "Y" 1 0
  let vals : io.Inputs := fun i => match i with
    | ⟨0,_⟩ => fun _=>Ext.fin 0
  let s : State Ext :=
    {mem:=fun _ _=>Cell.mk .fp32 (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j active; change Fin 1 at i; fin_cases i; exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × PUnit at j
      have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i j active; change Fin 1 at i; fin_cases i
      change Fin 1 × PUnit at j
      have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 1 at i; fin_cases i; rfl
#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.ChunkCumsumKernel.RoundedFP
