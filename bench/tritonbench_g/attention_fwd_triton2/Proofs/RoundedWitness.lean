import bench.tritonbench_g.attention_fwd_triton2.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.AttentionFwdTriton2.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Whole001 Source Whole Machine Interface
noncomputable section
private def st : Strides := ⟨96,96,96,1⟩
private def p : Parameters := ⟨"Q","K","V","QS","KS","O",st,st,st,st,1,1,1⟩
private def vals : (IO.FP.io p).Inputs :=
  Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
    (Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
      (Fin.cases (fun _=>Ext.fin 0) (fun i=>i.elim0)))))
private def bound (r : RegionName) :=
  if r ∈ (["Q","K","V","O"] : List RegionName) then 96 else
  if r ∈ (["QS","KS"] : List RegionName) then 1 else 0
private def initial : State Ext where
  mem := fun _ _=> .mk .real (.fin 0)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

theorem legal_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible p vals ∧
    StandardInputs (IO.FP.io p) vals ∧ (IO.FP.io p).InBounds bound vals ∧
    (IO.FP.io p).InputCells vals initial ∧ programs (grid p)≠[] := by
  refine ⟨nearestExactSingle_admitsTable,⟨?_,?_⟩,?_,?_,?_,?_⟩
  · refine ⟨⟨0,0,0,0,0,0⟩,?_⟩
    constructor
    · intro _; exact ⟨rfl,rfl,rfl,rfl⟩
    · intro _
      refine ⟨by decide,by decide,?_⟩
      intro s membership
      simp [p] at membership
      subst s
      decide
    · intro _ x member
      simp [baseWidths] at member
      rcases member with h|h <;> subst x <;> decide
  · decide
  · intro i j _
    change Fin 5 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r hr
      simp [IO.FP.io,windows,Interface.io,p,bound] at hr ⊢
      simp [hr.1,hr.2.1,hr.2.2.1,hr.2.2.2.1,hr.2.2.2.2.1,hr.2.2.2.2.2]
    · intro i j _
      change Fin 5 at i
      fin_cases i <;> exact j.1.isLt
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change offset p.o j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val < bound p.Out
      simp [offset,p,st,bound,Fin.eq_zero]
    · intro i; exact i.elim0
  · intro i j _
    change Fin 5 at i
    fin_cases i <;> rfl
  · have h : (0,0,0)∈programs (grid p) := by
      apply (mem_programs _ _ _ _).mpr
      exact ⟨by decide,by decide,by decide⟩
    intro he
    rw [he] at h
    exact List.not_mem_nil h

#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.AttentionFwdTriton2.RoundedFP
