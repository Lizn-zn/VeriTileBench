import bench.tritonbench_g.chunk_delta_fwd.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
open VeriTile Triton FP.Structural RoundedExt ChunkDeltaFwd Interface
noncomputable section
private def p : Parameters := ⟨1,1,1,1,1,1,1,1,1,1,1,1,1,1,Bool.true,Bool.true⟩
private def vals : (IO.FP.io p).Inputs :=
  Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
    (Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0) (fun i=>i.elim0))))
private def bound (r : RegionName) :=
  if r∈(["key","weight","value","initial","history","corrected","final"] : List RegionName) then 1 else 0
private def start : State Ext where
  mem:=fun _ _=>.mk .real (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

theorem legal_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible p vals ∧
    StandardInputs (IO.FP.io p) vals ∧ (IO.FP.io p).InBounds bound vals ∧
    (IO.FP.io p).InputCells vals start ∧ grid p≠[] := by
  refine ⟨nearestExactSingle_admitsTable,⟨by decide,by decide,by decide,by decide,rfl⟩,?_,?_,?_,?_⟩
  · intro i j _
    change Fin 4 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r h
      change r∉(["key","weight","value","initial","history","corrected","final"] : List RegionName) at h
      simp [bound,h]
    · intro i j _
      change Fin 4 at i
      fin_cases i <;> simp [IO.FP.io,windows,Interface.io,Interface.inputs,Interface.read,p,bound,Fin.eq_zero]
    · intro i j _
      change Fin 3 at i
      fin_cases i <;> simp [IO.FP.io,windows,Interface.io,Interface.outputs,Interface.write,p,bound,Fin.eq_zero]
    · intro i; exact i.elim0
  · intro i j _
    change Fin 4 at i
    fin_cases i <;> rfl
  · have h : (0,0)∈grid p := (mem_grid p (0,0)).mpr ⟨by decide,by decide⟩
    intro e; rw [e] at h; exact List.not_mem_nil h

#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
