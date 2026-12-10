import bench.tritonbench_g.attention_llama.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Source
noncomputable section
set_option maxHeartbeats 4000000

def aliasConfig : Config := { Q:="Q", K:="K", V:="V", Out:="Q", sqz:=1040,sqh:=1040,sqm:=0,sqk:=1,skz:=16,skh:=16,skn:=16,skk:=1,svz:=16,svh:=16,svk:=16,svn:=1,soz:=1040,soh:=1040,som:=16,son:=1,NH:=1,H:=65,N:=1,SP:=0,D:=16,causal:=Bool.false,fp8:=Bool.false }
private def vals : (IO.FP.io 1 aliasConfig).Inputs :=
  Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
    (Fin.cases (fun _=>(0:Int)) (Fin.cases (fun _=>(0:Int)) (fun i=>i.elim0)))))
private def bounds (rg : RegionName) := if rg="Q" then 1040 else if rg="K" ∨ rg="V" then 16 else 0
private def s : State Ext where
  mem := fun _ _=>.mk .fp16 (.fin 0)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d
private def a : TileIndex [1,1,65,16] := (0,0,0,0,())
private def b : TileIndex [1,1,65,16] := (0,0,64,0,())

theorem legal_cross_program_alias : AdmitsTable nearestExactSingle ∧ IO.FP.admissible 1 aliasConfig vals ∧
    StandardInputs (IO.FP.io 1 aliasConfig) vals ∧ (IO.FP.io 1 aliasConfig).InBounds bounds vals ∧
    (IO.FP.io 1 aliasConfig).InputCells vals s ∧
    (launch (Source.kernel aliasConfig) 1 aliasConfig (.fin 1)).programs.length=2 ∧
    aliasConfig.Out=aliasConfig.Q ∧ IOLayout.output aliasConfig a=IOLayout.query aliasConfig b ∧
    IOLayout.output aliasConfig a≠IOLayout.output aliasConfig b := by
  refine ⟨nearestExactSingle_admitsTable,⟨by decide,by decide,by decide,?_,?_⟩,?_,?_,?_,rfl,rfl,rfl,by decide⟩
  · intro x y eq
    change TileIndex [1,1,65,16] at x y
    rcases x with ⟨xb,xh,xr,xd,xu⟩; rcases y with ⟨yb,yh,yr,yd,yu⟩
    have hx:=xd.isLt; have hy:=yd.isLt
    simp [IOLayout.output,IOLayout.offset,aliasConfig,Fin.eq_zero] at eq
    have er : xr=yr := Fin.ext (by omega)
    have ed : xd=yd := Fin.ext (by omega)
    subst yr;subst yd
    rw [Subsingleton.elim yb xb,Subsingleton.elim yh xh,Subsingleton.elim yu xu]
  · simp [IOLayout.nativeDomain,aliasConfig]
  · intro i j active
    change Fin 5 at i; fin_cases i
    all_goals first | exact ⟨0,rfl,by norm_num [standardBound]⟩ | trivial
  · refine ⟨?_,?_,?_,?_⟩
    · intro rg hr
      change rg∉(["Q","K","V","Q"] : List RegionName) at hr
      simp [bounds] at hr ⊢
      simp [hr.1,hr.2.1,hr.2.2]
    · intro i j active
      change Fin 5 at i; fin_cases i
      · change TileIndex [1,1,65,16] at j
        change IOLayout.query aliasConfig j<1040
        have hd:=j.2.2.2.1.isLt
        simp [IOLayout.query,IOLayout.offset,aliasConfig,Fin.eq_zero] <;> omega
      · change TileIndex [1,1,1,16] at j
        change IOLayout.key aliasConfig j<16
        have hd:=j.2.2.2.1.isLt
        simp [IOLayout.key,IOLayout.offset,aliasConfig,Fin.eq_zero] <;> omega
      · change TileIndex [1,1,1,16] at j
        change IOLayout.value aliasConfig j<16
        have hd:=j.2.2.2.1.isLt
        simp [IOLayout.value,IOLayout.offset,aliasConfig,Fin.eq_zero] <;> omega
      · have h : Bool.false=Bool.true := active.2 (Or.inl rfl)
        cases h
      · have h : Bool.false=Bool.true := active.2 (Or.inr rfl)
        cases h
    · intro o j active
      change Fin 1 at o; fin_cases o
      change TileIndex [1,1,65,16] at j
      change IOLayout.output aliasConfig j<1040
      have hr:=j.2.2.1.isLt; have hd:=j.2.2.2.1.isLt
      simp [IOLayout.output,IOLayout.offset,aliasConfig,Fin.eq_zero]
      omega
    · intro i; exact i.elim0
  · intro i j active
    change Fin 5 at i; fin_cases i
    · rfl
    · rfl
    · rfl
    · have h : Bool.false=Bool.true := active.2 (Or.inl rfl)
      cases h
    · have h : Bool.false=Bool.true := active.2 (Or.inr rfl)
      cases h
#axiomsClean legal_cross_program_alias
end
end VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.RoundedFP
