import bench.tritonbench_g.fast_rms_layernorm.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section

private def h : Call :=
  { rows:=1,cols:=1,block:=1,positive:=by decide,covered:=by decide,blockLimit:=by decide,gemma:=Bool.false,eps:=0 }

private def vals (b : Bool) : (IO.FP.io h b).Inputs := fun i j => by
  have hd : (IO.FP.io h b).inputs[i].dtype = .real := by
    change Fin 5 at i
    fin_cases i <;> rfl
  rw [hd]
  exact Ext.fin 0

private def regions : List RegionName := ["x","w","r","dx","dw","y"]
private def bounds (r : RegionName) := if r∈regions then 1 else 0
private def initial : State Ext where
  mem:=fun _ _=>.mk .real (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

theorem legal_inputs (b : Bool) : AdmitsTable nearestExactSingle ∧ IO.FP.admissible h b (vals b) ∧
    StandardInputs (IO.FP.io h b) (vals b) ∧ (IO.FP.io h b).InBounds bounds (vals b) ∧
    (IO.FP.io h b).InputCells (vals b) initial ∧ 0<h.rows := by
  refine ⟨nearestExactSingle_admitsTable,?_,?_,?_,?_,by decide⟩
  · intro _ he
    exact False.elim (by simpa [h] using he)
  · intro i j _
    change Fin 5 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r hr
      change r∉regions at hr
      simp [bounds,hr]
    · intro i j _
      change Fin 5 at i
      fin_cases i <;> change j.1.val<1 <;> exact j.1.isLt
    · intro o j _
      cases b <;> change Fin 2 at o <;> fin_cases o <;> change j.1.val<1 <;> exact j.1.isLt
    · intro i; exact i.elim0
  · intro i j _
    change Fin 5 at i
    fin_cases i <;> rfl

#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
