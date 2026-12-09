import bench.pretrain_kernels.tasks.local_adamw_multi_foreach_vs_loop.Proofs.FP.Intervals
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph.Sequence
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 2000000

/-- Concatenate complete actual source phases in their execution order. -/
def body (kernels : List ComputeKernel) : List ComputeStmt :=
  kernels.flatMap ComputeKernel.surfaceBody

def prefixCode (kernels : List ComputeKernel) (n : Nat) := body (kernels.take n)

/-- An execution step for each phase of the actual kernel list. -/
abbrev Executions {α : Type} [Inhabited α] (M : Algebra α) (kernels : List ComputeKernel) :=
  ∀ (j : Fin kernels.length) (s : State α),
    {final : State α // run M (kernels.get j).surfaceBody s = some final}

def noPhase {α : Type} [Inhabited α] (M : Algebra α) : Executions M [] :=
  fun j => Fin.elim0 j

def consPhase {α : Type} [Inhabited α] {M : Algebra α} {first : ComputeKernel} {rest : List ComputeKernel}
    (head : ∀ s : State α, {final : State α // run M first.surfaceBody s = some final})
    (tail : Executions M rest) : Executions M (first :: rest) :=
  fun j => Fin.cases (motive := fun i => ∀ s : State α,
    {final : State α // run M ((first :: rest).get i).surfaceBody s = some final}) head tail j

theorem prefix_succ (kernels : List ComputeKernel) (n : Nat) (bound : n<kernels.length) :
    prefixCode kernels (n+1)=prefixCode kernels n ++ (kernels.get ⟨n,bound⟩).surfaceBody := by
  simp only [prefixCode,body,List.take_succ_eq_append_getElem bound,List.flatMap_append,
    List.flatMap_cons,List.flatMap_nil,List.append_nil,List.get_eq_getElem]

/-- Every successful source phase extends the actual successful prefixCode. -/
theorem prefix_executed {α : Type} [Inhabited α] (M : Algebra α) (kernels : List ComputeKernel)
    (execute : ∀ (j : Fin kernels.length) (s : State α),
      {final : State α // run M (kernels.get j).surfaceBody s=some final})
    (initial : State α) (n : Nat) (bound : n≤kernels.length) :
    ∃ final, run M (prefixCode kernels n) initial=some final := by
  induction n with
  | zero => exact ⟨initial, by simp [prefixCode, body, run]⟩
  | succ n ih =>
    obtain ⟨middle,previous⟩ := ih (by omega)
    obtain ⟨final,current⟩ := execute ⟨n,by omega⟩ middle
    refine ⟨final,?_⟩
    rw [prefix_succ kernels n (by omega),run_append,previous]
    simpa only [Option.bind_some] using current

structure Trace {α : Type} [Inhabited α] (M : Algebra α)
    (kernels : List ComputeKernel) (initial : State α) where
  states : Nat → State α
  zero : states 0=initial
  step : ∀ j : Fin kernels.length,
    run M (kernels.get j).surfaceBody (states j.val)=some (states (j.val+1))
  complete_run : run M (body kernels) initial=some (states kernels.length)

/-- The trace chooses only actual successful prefixCode results. Every transition
and the complete source execution remain part of the resulting certificate. -/
theorem trace_exists {α : Type} [Inhabited α] (M : Algebra α) (kernels : List ComputeKernel)
    (execute : ∀ (j : Fin kernels.length) (s : State α),
      {final : State α // run M (kernels.get j).surfaceBody s=some final})
    (initial : State α) : Nonempty (Trace M kernels initial) := by
  classical
  have all : ∀ n : Nat, ∃ s : State α,
      n≤kernels.length → run M (prefixCode kernels n) initial=some s := by
    intro n
    by_cases h : n≤kernels.length
    · obtain ⟨s,ran⟩ := prefix_executed M kernels execute initial n h
      exact ⟨s,fun _ => ran⟩
    · exact ⟨initial,fun hn => (h hn).elim⟩
  choose states runs using all
  refine ⟨⟨states,?_,?_,?_⟩⟩
  · have h : some initial = some (states 0) := by
      simpa [prefixCode, body, run] using runs 0 (Nat.zero_le _)
    exact (Option.some.inj h).symm
  · intro j
    have h := runs (j.val+1) (by have hj:=j.isLt;omega)
    rw [prefix_succ kernels j.val j.isLt,run_append,runs j.val (Nat.le_of_lt j.isLt)] at h
    simpa only [Option.bind_some] using h
  · simpa only [prefixCode,List.take_length] using runs kernels.length (Nat.le_refl _)

#axiomsClean prefix_succ
#axiomsClean prefix_executed
#axiomsClean trace_exists
end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph.Sequence
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph.Sequence
open VeriTile Triton FP.Structural
noncomputable section
set_option maxHeartbeats 2000000

theorem Trace.prefix_run {α : Type} [Inhabited α] {M : Algebra α} {kernels : List ComputeKernel}
    {initial : State α} (t : Trace M kernels initial) (n : Nat) (bound : n≤kernels.length) :
    run M (prefixCode kernels n) initial=some (t.states n) := by
  induction n with
  | zero => simp [prefixCode,body,run,t.zero]
  | succ n ih =>
    rw [prefix_succ kernels n (by omega),run_append,ih (by omega)]
    simpa only [Option.bind_some] using t.step ⟨n,by omega⟩

theorem Trace.safe {α : Type} [Inhabited α] {M : Algebra α} {kernels : List ComputeKernel}
    {initial : State α} (t : Trace M kernels initial) (bounds : RegionName → Nat)
    (each : ∀ j : Fin kernels.length,
      Safety.traceSafeList M bounds (kernels.get j).surfaceBody (t.states j.val)) :
    Safety.traceSafeList M bounds (body kernels) initial := by
  have prefixes : ∀ (n : Nat), n≤kernels.length → Safety.traceSafeList M bounds (prefixCode kernels n) initial := by
    intro n
    induction n with
    | zero => intro _; simp [prefixCode,body,Safety.traceSafeList]
    | succ n ih =>
      intro bound
      rw [prefix_succ kernels n (by omega),Safety.traceSafeList_append]
      refine ⟨ih (by omega),?_⟩
      intro after executed
      have same : after=t.states n := Option.some.inj (executed.symm.trans (t.prefix_run n (by omega)))
      subst after
      exact each ⟨n,by omega⟩
  simpa only [prefixCode,List.take_length] using prefixes kernels.length (Nat.le_refl _)

#axiomsClean Trace.prefix_run
#axiomsClean Trace.safe
end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph.Sequence
