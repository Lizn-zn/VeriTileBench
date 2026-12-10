import bench.tritonbench_g.token_attn_reduceV.FPEquiv
import bench.tritonbench_g.token_attn_reduceV.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.TokenAttnReduceVGridYChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt TokenAttnReduceV
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 24000
private def sumPrimitive (M : Algebra Ext) : SumPrimitive Ext where
  apply := fun p {_} ax keep xs => (M.reduceSumTyped p .fp32 ax keep xs).getD (fun _=>Ext.fin 0)
private theorem withSum_eq (r : Rounding) (plans : Plans) :
    withSum (RoundedKernelPair.backend r plans) (sumPrimitive (RoundedKernelPair.backend r plans)) = RoundedKernelPair.backend r plans := by
  let M := RoundedKernelPair.backend r plans
  have eq : (withSum M (sumPrimitive M)).reduceSumTyped = M.reduceSumTyped := by
    funext p d sh ax keep xs
    cases d <;> rfl
  unfold withSum
  calc
    _ = { M with reduceSumTyped := M.reduceSumTyped } := congrArg (fun f => {M with reduceSumTyped := f}) eq
    _ = M := by cases M; rfl

private def prog (pid : Grid.PID) : LaunchProgram :=
  { clearRegisters := Bool.true, pids := fun ax=>if ax=0 then pid.1 else if ax=1 then pid.2 else 0,
    numPids := some fun _=>0 }
private theorem serialized (k : ComputeKernel) (B H : Nat) (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [launch k B H] order) :
    ∃ ids : List Grid.PID, ids.Perm (Grid.fullGrid B H) ∧ order=ids.map (fun i => (k,prog i)) := by
  exact serialization_mapped k (Grid.fullGrid B H) prog (fun g => (g.pids 0,g.pids 1))
    (fun i => by cases i; simp [prog]) order h
private theorem unique_perm (p : Parameters) (l r : List Grid.PID) (perm : l.Perm r) (u : Grid.Unique p r) : Grid.Unique p l := by
  intro e he f hf eq
  exact u e ((Grid.mem_events p r e).mpr (perm.mem_iff.mp ((Grid.mem_events p l e).mp he)))
    f ((Grid.mem_events p r f).mpr (perm.mem_iff.mp ((Grid.mem_events p l f).mp hf))) eq

specification equivalence (p : Parameters) (B H : Nat) (counts : Fin B → Nat) (R : Rules) : original p B H counts ≡[R] candidate p B H counts := by
  apply RoundedKernelPair.of_strict_launches_on R.assumptions (original p B H counts) (candidate p B H counts) rfl
    (fun M=>withSum M (sumPrimitive M)=M) withSum_eq
  intro M sumEq allowed xs ys hxs hys vals dom bounds bounded initial cells
  let S := sumPrimitive M
  obtain ⟨l,lp,le⟩ := serialized (kernel p) B H (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized (affineKernel p) B H (ys vals) (hys vals)
  have ls : runsOn (xs vals) M=l.map (Interface.invocation M S p) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,LaunchProgram.on,Interface.invocation,S,sumEq]
  have rs : runsOn (ys vals) M=r.map (Interface.affineInvocation M S p) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,LaunchProgram.on,Interface.affineInvocation,Interface.invocation,S,sumEq]
  have il : (Interface.programIO M S p B H counts l).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (Interface.programIO M S p B H counts r).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨sl,a,ha,va,fa⟩ := Interface.implements M S p B H counts l lp.symm dom.1.1 (unique_perm p l _ lp dom.1.2.1) vals dom.1.2.2 bounds bounded initial il
  obtain ⟨sr,b,hb,vb,fb⟩ := Interface.implements M S p B H counts r rp.symm dom.1.1 (unique_perm p r _ rp dom.1.2.1) vals dom.1.2.2 bounds bounded initial ir
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial; rw [rs]; exact (AffineEquivalence.schedule_safety M S p r bounds initial).mp sr
  · change runSchedule (runsOn (xs vals) M) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b; rw [rs]; exact (AffineEquivalence.schedule_execution M S p r initial).symm.trans hb
  · intro o j active; exact (va o j active).trans (vb o j active).symm

private def witnessParameters : Parameters := ⟨"Prob","V","Out",⟨"Tokens"⟩,⟨"Request"⟩,⟨"Start"⟩,⟨"Length"⟩,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1,1⟩
private def counts : Fin 1 → Nat := fun _ => 0
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessParameters 1 1 counts).Inputs,
      IO.FP.admissible witnessParameters 1 1 counts vals ∧ StandardInputs (IO.FP.io witnessParameters 1 1 counts) vals ∧
      ∃ bounds s, (IO.FP.io witnessParameters 1 1 counts).InBounds bounds vals ∧ (IO.FP.io witnessParameters 1 1 counts).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessParameters 1 1 counts).Inputs := fun i _ => defaultValue (IO.FP.io witnessParameters 1 1 counts).inputs[i].dtype
  let s : State Ext :=
    { mem := fun r _ => if r="Length" ∨ r="Start" ∨ r="Tokens" ∨ r="Request" then Cell.mk .int 0 else Cell.mk .fp32 (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessParameters 1 1 counts).buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,?_,?_,bounds,s,?_,?_⟩
  · refine ⟨?_,?_,?_,?_,?_,?_⟩
    · intro reg h; rcases h with h|h|h|h|h|h <;> subst reg <;> decide
    · intro e he f hf eq
      have de := (Grid.mem_fullGrid 1 1 e.1).mp ((Grid.mem_events _ _ e).mp he)
      have df := (Grid.mem_fullGrid 1 1 f.1).mp ((Grid.mem_events _ _ f).mp hf)
      apply Prod.ext
      · apply Prod.ext <;> omega
      · change (show TileIndex [1] from e.2) = f.2
        exact Subsingleton.elim _ _
    · intro b h; rfl
    · intro b h; exact Int.le_refl 0
    · intro b h; exact Int.le_refl 0
    · intro b n h hn ha; exact Int.le_refl 0
  · intro i j h; change Fin 6 at i; fin_cases i
    · trivial
    · trivial
    · trivial
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j h; change Fin 6 at i; fin_cases i
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · change Fin 1 × PUnit at j; have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
      · exact False.elim (Nat.not_lt_zero _ h.2.2)
      · exact False.elim (Nat.not_lt_zero _ h.2)
      · exact False.elim (Nat.not_lt_zero _ h.2)
    · intro i j _; change Fin 1 at i; fin_cases i
      change Fin 1 × Fin 1 × Fin 1 × PUnit at j; have eq : j=(0,0,0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 6 at i; fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.TokenAttnReduceVGridYChecked.RoundedFP
