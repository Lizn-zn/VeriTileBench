import bench.tritonbench_g.attention_kernel.FPEquiv
import bench.support.FP.Rounded.Roundings
import bench.tritonbench_g.attention_kernel.Proofs.RoundedCastSlots
namespace VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Whole001 Source Whole Machine Whole002
noncomputable section
private def st : Strides := ⟨16,16,16,1⟩
private def p : Parameters := ⟨.fp16,"Q","K","V","Bias","O",st,st,st,⟨128,128,128,1⟩,st,1,1,1,16,16,16,1⟩
private def vals : (IO.FP.io p).Inputs :=
  Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
    (Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0) (fun i=>i.elim0))))
private def bound (r : RegionName) :=
  if r ∈ (["Q","K","V","O"] : List RegionName) then 16 else
  if r="Bias" then 128 else 0
private def initial : State Ext where
  mem := fun _ _=> .mk .fp16 (.fin 0)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

theorem legal_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible p vals ∧
    StandardInputs (IO.FP.io p) vals ∧ (IO.FP.io p).InBounds bound vals ∧
    (IO.FP.io p).InputCells vals initial ∧ programs (grid p)≠[] := by
  refine ⟨nearestExactSingle_admitsTable,⟨?_,?_,?_⟩,?_,?_,?_,?_⟩
  · refine ⟨⟨0,0,0,0,0⟩,?_⟩
    constructor
    · intro _
      refine ⟨by decide,by decide,by decide,by decide,by decide,by decide,?_⟩
      intro s mem
      simp [p] at mem
      subst s
      constructor <;> decide
    · intro _ x mem
      simp [bases] at mem
      subst x
      decide
  · decide
  · constructor <;> decide
  · intro i j _
    change Fin 4 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r hr
      simp [IO.FP.io,windows,IO.attentionIO,p,bound] at hr ⊢
      simp [hr.1,hr.2.1,hr.2.2.1,hr.2.2.2.1,hr.2.2.2.2]
    · intro i j _
      change Fin 4 at i
      fin_cases i
      · change IO.address p p.q j<bound p.Q
        simp [IO.address,offset,p,st,bound,Fin.eq_zero]
      · change IO.address p p.k j<bound p.K
        simp [IO.address,offset,p,st,bound,Fin.eq_zero]
      · change IO.address p p.v j<bound p.V
        simp [IO.address,offset,p,st,bound,Fin.eq_zero]
      · change IO.biasAddress p j<bound p.Bias
        simp [IO.biasAddress,p,bound,Fin.eq_zero]
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change IO.address p p.o j<bound p.Out
      simp [IO.address,offset,p,st,bound,Fin.eq_zero]
    · intro i; exact i.elim0
  · intro i j _
    change Fin 4 at i
    fin_cases i <;> rfl
  · have h : (0,0,0)∈programs (grid p) := by
      apply (mem_programs _ _ _ _).mpr
      exact ⟨by decide,by decide,by decide⟩
    intro he
    rw [he] at h
    exact List.not_mem_nil h

theorem slot_agreement_witness : AdmitsTable nearestExactSingle ∧ CastSlots nearestExactSingle := by
  exact ⟨nearestExactSingle_admitsTable,by constructor <;> intro x <;> simp [nearestExactSingle,exactSingle,arith,nearest,kindFormat,format]⟩

#axiomsClean slot_agreement_witness
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
