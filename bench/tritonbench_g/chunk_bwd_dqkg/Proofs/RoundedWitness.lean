import bench.tritonbench_g.chunk_bwd_dqkg.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Whole KernelNativeCarrier
noncomputable section
private def c : Config := ⟨1,1,1,1,1,1⟩
private def vals : (IO.FP.io c).Inputs :=
  Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
    (Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
      (Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
        (Fin.cases (fun _=>Ext.fin 0) (fun i=>i.elim0)))))))
private def bounds (r : RegionName) := if r∈regions then 1 else 0
private def initial : State Ext where
  mem:=fun r _=> if r∈(["q","k","v","do"] : List RegionName) then .mk .fp32 (.fin 0) else .mk .real (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

theorem legal_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible c vals ∧
    StandardInputs (IO.FP.io c) vals ∧ (IO.FP.io c).InBounds bounds vals ∧
    (IO.FP.io c).InputCells vals initial ∧ allCTAs c≠[] := by
  refine ⟨nearestExactSingle_admitsTable,trivial,?_,?_,?_,?_⟩
  · intro i j _
    change Fin 7 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r h; change r∉regions at h; simp [bounds,h]
    · intro i j _
      change Fin 7 at i
      fin_cases i <;> (change TileShape.linearIndex [1] j < 1; simp [TileShape.linearIndex,Fin.eq_zero])
    · intro o j _
      change Fin 3 at o
      fin_cases o <;> (change TileShape.linearIndex [1] j < 1; simp [TileShape.linearIndex,Fin.eq_zero])
    · intro i; exact i.elim0
  · intro i j _
    change Fin 7 at i
    fin_cases i <;> rfl
  · let a : CTA c := ⟨⟨0,by decide⟩,⟨0,by decide⟩,⟨0,by decide⟩⟩
    have h:=mem_allCTAs c a
    intro e; rw [e] at h; exact List.not_mem_nil h
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
