import bench.tritonbench_g.flash_attn.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.FlashAttnScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FlashAttn FlashAttn.ActualSource
noncomputable section
private def s : Strides := ⟨2064,2064,16,1⟩
private def x : Layout := ⟨⟨1,1,129,16,Bool.true⟩,s,s,s,⟨0,0,0,1⟩,fun _ _ _=>0⟩
private def vals : (IO.FP.io x).Inputs :=
  Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
    (Fin.cases (fun _=>Ext.fin 0) (fun i=>i.elim0)))
private def bounds (r : RegionName) :=
  if r∈(["Q","K","V","O","L"] : List RegionName) then 2064 else 0
private def initial : State Ext where
  mem:=fun _ _=>.mk .real (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

theorem legitimate_overlap :
    AdmitsTable nearestExactSingle ∧ IO.FP.admissible x vals ∧
    StandardInputs (IO.FP.io x) vals ∧ (IO.FP.io x).InBounds bounds vals ∧
    (IO.FP.io x).InputCells vals initial ∧ x.shape.Valid ∧
    ¬OutputInjective x ∧ (0,0)∈programs (parameters x) ∧ (1,0)∈programs (parameters x) := by
  refine ⟨nearestExactSingle_admitsTable,trivial,?_,?_,?_,⟨by decide,by decide,by decide,by decide⟩,?_,?_,?_⟩
  · intro i j _
    change Fin 3 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r h
      change r∉(["Q","K","V","O","L"] : List RegionName) at h
      simp [bounds,h]
    · intro i j _
      change Fin 3 at i
      fin_cases i
      all_goals
        change FlashAttn.address s j.1.val j.2.1.val j.2.2.1.val j.2.2.2.1.val<2064
        have hn : j.2.2.1.val<129 := j.2.2.1.isLt
        have hd : j.2.2.2.1.val<16 := j.2.2.2.1.isLt
        simp [FlashAttn.address,s,Fin.eq_zero]
        omega
    · intro i j _
      change Fin 2 at i
      fin_cases i
      · change j.1.val*0+j.2.1.val*0+j.2.2.1.val*0+j.2.2.2.1.val*1<2064
        have hd : j.2.2.2.1.val<16 := j.2.2.2.1.isLt
        omega
      · change (j.1.val*1+j.2.1.val)*129+j.2.2.1.val<2064
        have h1 : j.1.val<1:=j.1.isLt
        have h2 : j.2.1.val<1:=j.2.1.isLt
        have hn : j.2.2.1.val<129:=j.2.2.1.isLt
        omega
    · intro i; exact i.elim0
  · intro i j _
    change Fin 3 at i
    fin_cases i <;> rfl
  · intro h
    have he := h 0 0 0 0 0 0 128 0
      ⟨by decide,by decide,by decide,by decide⟩
      ⟨by decide,by decide,by decide,by decide⟩ rfl
    omega
  · exact (program_valid x (0,0)).mpr ⟨by decide,by decide⟩
  · exact (program_valid x (1,0)).mpr ⟨by decide,by decide⟩
#axiomsClean legitimate_overlap
end
end VeriTile.Bench.Repairs.FlashAttnScalarABIChecked.RoundedFP
