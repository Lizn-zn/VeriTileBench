import bench.tritonbench_g.sgmv_expand_slice.FPEquiv
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section

private def p : KernelArgs :=
  ⟨"X","W","Y","starts","lengths","adapters",1,1,1,1,1,1,1,1,1,0,0⟩
private def shape : Shape := ⟨1,1,1,1,1,1,0,1⟩
private def segments : List Segment := [⟨0,1,some 0⟩]

private def vals : (IO.FP.io p shape segments).Inputs :=
  fun i => match i with
  | ⟨0,_⟩=>fun _=>Ext.fin 0
  | ⟨1,_⟩=>fun _=>Ext.fin 0
  | ⟨2,_⟩=>fun _=>Ext.fin 0
  | ⟨3,_⟩=>fun _=>(0:Int)
  | ⟨4,_⟩=>fun _=>(1:Int)
  | ⟨5,_⟩=>fun _=>(0:Int)
  | ⟨_+6,h⟩=>False.elim (by simp [IO.FP.io,ofMemory] at h)

private def bounds (r : RegionName) := if r∈[p.input,p.weight,p.output,p.starts,p.lengths,p.adapters] then 1 else 0
private def initial : State Ext where
  mem := fun r _=>if r=p.input then .mk .fp32 (.fin 0) else
    if r=p.weight then .mk .fp16 (.fin 0) else if r=p.output then .mk .real (.fin 0) else
      if r=p.lengths then .mk .int 1 else .mk .int 0
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

theorem legal_inputs :
    AdmitsTable nearestExactSingle ∧ IO.FP.admissible p shape segments vals ∧
    StandardInputs (IO.FP.io p shape segments) vals ∧
    (IO.FP.io p shape segments).InBounds bounds vals ∧
    (IO.FP.io p shape segments).InputCells vals initial ∧
    (launches (kernel (abi .w32 .w32 .w32 Bool.true)) p shape segments).length=1 ∧
    jobs shape.columns segments ≠ [] := by
  refine ⟨nearestExactSingle_admitsTable,?_,?_,?_,?_,rfl,by decide⟩
  · refine ⟨?_,?_,?_,rfl,rfl,rfl,by decide,?_⟩
    · intro j live
      have hj : j=⟨0,by decide⟩ := Fin.ext (by change j.val=0; have h:=j.isLt; change j.val<1 at h; omega)
      subst j
      exact ⟨rfl,rfl,rfl⟩
    · exact ⟨by decide,by decide,by decide,by decide,by decide⟩
    · intro seg h
      have hs : seg=⟨0,1,some 0⟩ := by simpa [segments] using h
      subst seg
      constructor
      · intro; decide
      · intro; decide
      · intro a h _
        have ha : a=0 := Option.some.inj h.symm
        subst a; decide
    · constructor <;> intros <;> rfl
  · intro i j active
    change Fin 6 at i
    fin_cases i <;> first | trivial | exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r outside
      simp [bounds,IO.FP.io,ofMemory] at outside ⊢
      exact outside
    · intro i j _
      change Fin 6 at i
      fin_cases i <;> simp [IO.FP.io,ofMemory,PublicIO.inputRead,bounds,shape,p,segments,Fin.eq_zero]
    · intro o j _
      change Fin 1 at o
      fin_cases o
      simp [IO.FP.io,ofMemory,PublicIO.outputWrite,bounds,shape,p,segments,Fin.eq_zero]
    · intro i; exact i.elim0
  · intro i j _
    change Fin 6 at i
    fin_cases i <;> rfl

#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
