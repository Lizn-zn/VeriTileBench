import bench.tritonbench_g.fast_ce_loss.FPEquiv
import bench.support.FP.Rounded.Roundings

/-! Admitted whole-table, standard legal input witnesses for the two zero-block public questions. -/

namespace VeriTile.Bench.Repairs.FastCeLoss.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource
noncomputable section
def emptyParameters : Parameters := ⟨"Logits",⟨"Labels"⟩,"Loss","LSE","Upstream",1,0,1,0,1,1,0,1,Bool.false,Bool.false⟩

theorem legal_empty_forward :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io emptyParameters (.forward 0)).Inputs,
      IO.FP.admissible emptyParameters (.forward 0) vals ∧ StandardInputs (IO.FP.io emptyParameters (.forward 0)) vals ∧
      ∃ bounds s,(IO.FP.io emptyParameters (.forward 0)).InBounds bounds vals ∧
        (IO.FP.io emptyParameters (.forward 0)).InputCells vals s := by
  let io := IO.FP.io emptyParameters (.forward 0)
  let vals : io.Inputs := fun i => match i with
    | ⟨0,_⟩ => fun _=>(-100:Int)
    | ⟨1,_⟩ => fun _=>Ext.fin 0
    | ⟨2,_⟩ => fun _=>Ext.fin 0
  let s : State Ext :=
    {mem:=fun r _=>if r="Labels" then Cell.mk .int (-100) else Cell.mk .real (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j active; change Fin 3 at i; fin_cases i
    · trivial
    all_goals exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 3 at i; fin_cases i
      · change PUnit at j; cases j; decide
      · change Fin 0 × PUnit at j; exact Fin.elim0 j.1
      · change PUnit at j; cases j; decide
    · intro i j active; change Fin 2 at i; fin_cases i <;> change PUnit at j <;> cases j <;> decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 3 at i; fin_cases i <;> rfl

theorem legal_empty_chunked :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io emptyParameters (.chunked 0 0)).Inputs,
      IO.FP.admissible emptyParameters (.chunked 0 0) vals ∧ StandardInputs (IO.FP.io emptyParameters (.chunked 0 0)) vals ∧
      ∃ bounds s,(IO.FP.io emptyParameters (.chunked 0 0)).InBounds bounds vals ∧
        (IO.FP.io emptyParameters (.chunked 0 0)).InputCells vals s := by
  let io := IO.FP.io emptyParameters (.chunked 0 0)
  let vals : io.Inputs := fun i => match i with
    | ⟨0,_⟩ => fun _=>(-100:Int)
    | ⟨1,_⟩ => fun _=>Ext.fin 0
    | ⟨2,_⟩ => fun _=>Ext.fin 0
  let s : State Ext :=
    {mem:=fun r _=>if r="Labels" then Cell.mk .int (-100) else Cell.mk .real (.fin 0)
     regs:=fun _ _ _=>none
     pids:=fun _=>0
     numPids:=fun _=>1
     undef:=fun d _ _=>defaultValue d}
  let bounds (r : RegionName) := if r∈io.buffers then 1 else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j active; change Fin 3 at i; fin_cases i
    · trivial
    all_goals exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h=>if_neg h,?_,?_,?_⟩
    · intro i j active; change Fin 3 at i; fin_cases i
      · change PUnit at j; cases j; decide
      · change Fin 0 × PUnit at j; exact Fin.elim0 j.1
      · change PUnit at j; cases j; decide
    · intro i j active; change Fin 2 at i; fin_cases i <;> change PUnit at j <;> cases j <;> decide
    · intro i; exact i.elim0
  · intro i j active; change Fin 3 at i; fin_cases i <;> rfl
#axiomsClean legal_empty_forward
#axiomsClean legal_empty_chunked
end
end VeriTile.Bench.Repairs.FastCeLoss.RoundedFP
