import bench.tritonbench_g.attention_forward_triton.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Source Whole AttentionIO
noncomputable section
private def p : Parameters := ⟨"Q","K","V","QS","KS","O",⟨0,0,0,1⟩,⟨0,0,0,1⟩,⟨0,0,0,1⟩,⟨0,0,0,1⟩,1,1,1⟩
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
  · constructor <;> decide
  · intro b hb h hh n hn dd hd b' hb' h' hh' n' hn' dd' hd' eq
    change b<1 at hb;change h<1 at hh;change n<1 at hn
    change b'<1 at hb';change h'<1 at hh';change n'<1 at hn'
    simp [logicalAddress,p] at eq
    omega
  · intro i j _
    change Fin 5 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r hr
      simp [IO.FP.io,ofMemory,memory,p,bound] at hr ⊢
      simp [hr.1,hr.2.1,hr.2.2.1,hr.2.2.2.1,hr.2.2.2.2.1,hr.2.2.2.2.2]
    · intro i j _
      change Fin 5 at i
      fin_cases i
      · change dataAddress p.q j < bound p.Q
        simp [dataAddress,p,bound]
      · change dataAddress p.k j < bound p.K
        simp [dataAddress,p,bound]
      · change dataAddress p.v j < bound p.V
        simp [dataAddress,p,bound]
      · change scaleAddress p 128 j < bound p.QS
        simp [scaleAddress,p,bound,Fin.eq_zero]
      · change scaleAddress p 64 j < bound p.KS
        simp [scaleAddress,p,bound,Fin.eq_zero]
    · intro o j _
      change Fin 1 at o
      fin_cases o
      simpa [IO.FP.io,ofMemory,memory,outputChannels,dataAddress,p,bound] using j.2.2.2.1.isLt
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
end VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
