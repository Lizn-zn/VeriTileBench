import bench.tritonbench_g.iv_dependent_matmul.Proofs.RoundedExecution
import bench.tritonbench_g.iv_dependent_matmul.Proofs.GridSafety
namespace VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.IvDependentMatmul FPValue Kernels Whole SourceArithmetic
open SourceSafety (Windows geometryState)
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]
local instance : Inhabited Word := ⟨FP.Value.zero .fp32⟩
private theorem append_safe (M : Algebra α) (bounds : RegionName → Nat)
    (a b : List ComputeStmt) (s t : State α)
    (ha : Safety.traceSafeList M bounds a s) (ran : run M a s=some t)
    (hb : Safety.traceSafeList M bounds b t) : Safety.traceSafeList M bounds (a++b) s := by
  rw [Safety.traceSafeList_append]
  refine ⟨ha,?_⟩
  intro u hu
  have eq := Option.some.inj (ran.symm.trans hu)
  simpa only [←eq] using hb

private theorem range_safe (M : Algebra α) (bounds : RegionName → Nat)
    (idx : RegName) (body : List ComputeStmt) (stop : Nat) (P : Nat → State α → Prop)
    (one : ∀ i, i < stop → ∀ s, P i s → ∃ q,
      run M body (s.setReg idx .int [] (fun _ => (i : Int)))=some q ∧ P (i+1) q)
    (safe : ∀ i, i < stop → ∀ s, P i s → Safety.traceSafeList M bounds body (s.setReg idx .int [] (fun _ => (i : Int))))
    (s : State α) (start : Nat) (bound : start ≤ stop) (initial : P start s) :
    Safety.rangeIntSafe M bounds idx (start : Int) (stop : Int) 1 body s := by
  have go : ∀ n i, i+n=stop → ∀ s, P i s → Safety.rangeIntSafe M bounds idx (i : Int) (stop : Int) 1 body s := by
    intro n
    induction n with
    | zero =>
      intro i hi s hs
      have eq : i=stop := by omega
      subst i
      rw [Safety.rangeIntSafe_unfold]
      simp
    | succ n ih =>
      intro i hi s hs
      have lt : i < stop := by omega
      obtain ⟨q,hq,hP⟩ := one i lt s hs
      rw [Safety.rangeIntSafe_unfold]
      simpa only [show ¬(1:Nat)=0 by omega,if_false,show (i : Int) < (stop : Int) by exact_mod_cast lt,if_true,hq,← Int.natCast_add] using
        And.intro (safe i lt s hs) (ih (i+1) (by omega) q hP)
  exact go (stop-start) start (by omega) s initial

theorem actual_safe (round : Rounding) (plans : Plans) (r : Request) (graph : Graph)
    (bounds : RegionName → Nat) (W : Windows r bounds) (pid : Nat)
    (hp : pid < programs r) (initial : State Ext) :
    TraceSafe (model round plans) bounds (Kernel.quotation r.schedule graph r.parameters)
      {initial with pids:=fun ax => if ax=0 then pid else 0} := by
  let s : State Ext := {initial with pids:=fun ax => if ax=0 then pid else 0}
  let p := r.parameters
  obtain ⟨t,ht,htr⟩ := prologueWithPointers_run round plans r.schedule p s
  let P := fun cur t => ∃ acc, ReadyAt r.schedule p s t cur acc
  have one : ∀ cur, cur < count p → ∀ u, P cur u → ∃ v,
      run (model round plans) (Kernels.body r.schedule graph p)
        (u.setReg "k" .int [] (fun _ => (cur : Int)))=some v ∧ P (cur+1) v := by
    intro cur _ u ⟨acc,h⟩
    obtain ⟨v,hv,hR⟩ := body_run round plans r.schedule graph p s u cur acc h
    exact ⟨v,hv,_,hR⟩
  have safe : ∀ cur, cur < count p → ∀ u, P cur u → Safety.traceSafeList (model round plans) bounds (Kernels.body r.schedule graph p)
        (u.setReg "k" .int [] (fun _ => (cur : Int))) := by
    intro cur _ u ⟨acc,h⟩
    apply SourceSafety.body_safe _ _ r.schedule graph p u cur (aBase p s) (bBase p s)
      h.1.aptr h.1.bptr h.1.offk
    · simpa only [SourceSafety.Pointers,Pointers,aPointerAt,bPointerAt,aOffset,bOffset] using h.2
    · intro i hi
      apply W.input
      simpa only [FPValue.aOffset,FPValue.aBase,FPValue.row,FPValue.rowBlock,FPValue.columnsGrid,
        aBase,row,rowBlock,columnsGrid,aOffset,
        instanceState,s,p,Request.parameters] using loadA_bound r geometryState pid cur hp i hi
    · intro i hi
      apply W.weight
      simpa only [FPValue.bOffset,FPValue.bBase,FPValue.col,FPValue.colBlock,FPValue.columnsGrid,
        bBase,col,colBlock,columnsGrid,bOffset,
        instanceState,s,p,Request.parameters] using loadB_bound r geometryState pid cur hp i hi
  have hs := range_safe (model round plans) bounds "k" (Kernels.body r.schedule graph p)
    (count p) P one safe t 0 (by omega) ⟨_,htr⟩
  obtain ⟨u,hu,hur⟩ := loop_run round plans r.schedule graph p s t 0 _ htr
  have ran : run (model round plans)
      [.forRangeInt "k" (.constInt 0) (stopOp p) (.constNat 1) (Kernels.body r.schedule graph p)] t=some u := by
    rw [SourceArithmetic.loop_run (model round plans) p (Kernels.body r.schedule graph p) t]
    exact hu
  have loopSafe : Safety.traceSafeList (model round plans) bounds
      [.forRangeInt "k" (.constInt 0) (stopOp p) (.constNat 1) (Kernels.body r.schedule graph p)] t := by
    apply Safety.traceSafeList_cons_intro
    · simpa [Safety.stepSafe_unfold,SourceSafety.stopOp_safe (model round plans) bounds p t,Safety.safeOp_unfold,SourceArithmetic.stopOp_eval (model round plans) p t,evalOp_unfold,numeric,bop,
        Option.bind,count] using hs
    · intro v _; exact Safety.traceSafeList_nil _ _ _
  rw [Kernel.quotation_eq]
  change Safety.traceSafeList _ bounds (Kernels.source r.schedule graph p).surfaceBody s
  rw [Kernels.source_split]
  apply append_safe _ _ _ _ _ _
    (append_safe _ _ _ _ _ _ (SourceSafety.prologue_safe _ _ _ _ _) ht loopSafe)
    (by rw [run_append,ht];exact ran)
  apply SourceSafety.suffix_safe _ _ p u _ _ _ hur.pm hur.pn hur.acc
  intro i j hi hj
  apply W.output
  have h := output_bound r _ _ hi hj
  simpa only [p,Request.parameters,rowBlock,colBlock,columnsGrid,s,
    offset,Nat.one_mul,Nat.mul_comm] using h

#axiomsClean actual_safe
end
end VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
