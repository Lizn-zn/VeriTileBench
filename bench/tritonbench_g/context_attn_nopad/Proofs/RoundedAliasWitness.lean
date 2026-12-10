import bench.tritonbench_g.context_attn_nopad.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.ContextAttnNopad.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.ContextAttnNopad Host Program
noncomputable section
private def t : Tensor3 := ⟨129,1,16,16,16,1⟩
private def out : Tensor3 := ⟨129,1,16,0,16,1⟩
private def c : Call := ⟨t,t,t,out,1,129,fun _=>0,fun _=>129⟩
private def r : Regions := ⟨"Q","K","V","V","Start","Length"⟩
private def vals : (IO.FP.io c r).Inputs :=
  Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
    (Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>(0:Int))
      (Fin.cases (fun _=>(129:Int)) (fun i=>i.elim0)))))
private def bounds (rg : RegionName) :=
  if rg="Q"∨rg="K"∨rg="V" then 2064 else if rg="Start"∨rg="Length" then 1 else 0
private def initial : State Ext where
  mem := fun rg _=>if rg="Start" then .mk .int 0 else if rg="Length" then .mk .int 129 else .mk .real (.fin 0)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d
private def a : IOData.Coordinate c := (⟨0,by decide⟩,⟨0,by decide⟩,⟨0,by decide⟩,⟨0,by decide⟩,())
private def b : IOData.Coordinate c := (⟨0,by decide⟩,⟨0,by decide⟩,⟨128,by decide⟩,⟨0,by decide⟩,())

theorem legitimate_alias : AdmitsTable nearestExactSingle ∧ IO.FP.admissible c r vals ∧
    StandardInputs (IO.FP.io c r) vals ∧ (IO.FP.io c r).InBounds bounds vals ∧
    (IO.FP.io c r).InputCells vals initial ∧ c.blocks=2 ∧ r.out=r.value ∧
    a≠b ∧ IOData.active c a ∧ IOData.active c b ∧
    IOData.address c c.o a=IOData.address c c.o b ∧
    IOData.address c c.o a=IOData.address c c.v a := by
  refine ⟨nearestExactSingle_admitsTable,⟨by decide,by decide,?_,?_⟩,?_,?_,?_,rfl,rfl,by decide,by change 0<129; decide,by change 128<129; decide,rfl,rfl⟩
  · intro j; rfl
  · intro j; rfl
  · intro i j _
    change Fin 5 at i
    fin_cases i
    all_goals first | exact ⟨0,rfl,by norm_num [standardBound]⟩ | trivial
  · refine ⟨?_,?_,?_,?_⟩
    · intro rg h
      change rg∉(["Q","K","V","Start","Length","V"] : List RegionName) at h
      simp [bounds] at h ⊢
      simp [h.1,h.2.1,h.2.2.1,h.2.2.2.1,h.2.2.2.2]
    · intro i j active
      change Fin 5 at i
      fin_cases i
      all_goals try (exact j.1.isLt)
      all_goals
        change IOData.active c j at active
        have hj : j.2.2.1.val<129 := active
        have hd : j.2.2.2.1.val<16 := j.2.2.2.1.isLt
        change IOData.address c t j<2064
        simp [IOData.address,Tensor3.offset,c,t,Fin.eq_zero]
        omega
    · intro o j active
      change Fin 1 at o
      fin_cases o
      change IOData.address c out j<2064
      have hd : j.2.2.2.1.val<16 := j.2.2.2.1.isLt
      simp [IOData.address,Tensor3.offset,c,out,Fin.eq_zero]
      omega
    · intro i; exact i.elim0
  · intro i j _
    change Fin 5 at i
    fin_cases i <;> rfl
#axiomsClean legitimate_alias
end
end VeriTile.Bench.Repairs.ContextAttnNopad.KernelOnly.RoundedFP
