import bench.tritonbench_g.attn_fwd_causal.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.AttnFwdCausal.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Source Whole
noncomputable section
private def p : Parameters := ⟨"Q","K","V","QS","KS","O",1,1,1⟩
private def vals : (IO.FP.io p).Inputs :=
  Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
    (Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
      (Fin.cases (fun _=>Ext.fin 0) (fun i=>i.elim0)))))
private def bounds (r : RegionName) :=
  if r ∈ (["Q","K","V","O"] : List RegionName) then 128 else
  if r="QS"∨r="KS" then 1 else 0
private def initial : State Ext where
  mem:=fun _ _=>.mk .real (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

theorem legal_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible p vals ∧
    StandardInputs (IO.FP.io p) vals ∧ (IO.FP.io p).InBounds bounds vals ∧
    (IO.FP.io p).InputCells vals initial ∧ programs (grid p)≠[] := by
  refine ⟨nearestExactSingle_admitsTable,⟨by decide,by decide,by decide,by decide,by decide⟩,?_,?_,?_,?_⟩
  · intro i j _
    change Fin 5 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r h
      change r∉(["Q","K","V","QS","KS","O"] : List RegionName) at h
      simp [bounds] at h ⊢
      simp [h.1,h.2.1,h.2.2.1,h.2.2.2.1,h.2.2.2.2.1,h.2.2.2.2.2]
    · intro i j _
      change Fin 5 at i
      fin_cases i
      · change j.1.val*128+j.2.1.val*128+j.2.2.1.val*128+j.2.2.2.1.val*1<128
        have h1 := j.1.isLt
        have h2 := j.2.1.isLt
        have h3 := j.2.2.1.isLt
        have h4 := j.2.2.2.1.isLt
        change j.1.val<1 at h1
        change j.2.1.val<1 at h2
        change j.2.2.1.val<1 at h3
        change j.2.2.2.1.val<128 at h4
        omega
      · change j.1.val*128+j.2.1.val*128+j.2.2.2.1.val*1+j.2.2.1.val*128<128
        have h1 := j.1.isLt
        have h2 := j.2.1.isLt
        have h3 := j.2.2.1.isLt
        have h4 := j.2.2.2.1.isLt
        change j.1.val<1 at h1
        change j.2.1.val<1 at h2
        change j.2.2.1.val<1 at h3
        change j.2.2.2.1.val<128 at h4
        omega
      · change j.1.val*128+j.2.1.val*128+j.2.2.1.val*128+j.2.2.2.1.val*1<128
        have h1 := j.1.isLt
        have h2 := j.2.1.isLt
        have h3 := j.2.2.1.isLt
        have h4 := j.2.2.2.1.isLt
        change j.1.val<1 at h1
        change j.2.1.val<1 at h2
        change j.2.2.1.val<1 at h3
        change j.2.2.2.1.val<128 at h4
        omega
      · change j.1.val*1+j.2.1.val<1
        have h1 := j.1.isLt
        have h2 := j.2.1.isLt
        change j.1.val<1 at h1
        change j.2.1.val<1 at h2
        omega
      · change j.1.val*1+j.2.1.val<1
        have h1 := j.1.isLt
        have h2 := j.2.1.isLt
        change j.1.val<1 at h1
        change j.2.1.val<1 at h2
        omega
    · intro i j _
      change Fin 1 at i; fin_cases i
      change logicalAddress p j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val<128
      simpa [logicalAddress,p,Parameters.q,Fin.eq_zero] using j.2.2.2.1.isLt
    · intro i; exact i.elim0
  · intro i j _
    change Fin 5 at i
    fin_cases i <;> rfl
  · have h : (0,0,0)∈programs (grid p) := (mem_programs _ _ _ _).mpr ⟨by decide,by decide,by decide⟩
    intro e; rw [e] at h; exact List.not_mem_nil h
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.AttnFwdCausal.RoundedFP
