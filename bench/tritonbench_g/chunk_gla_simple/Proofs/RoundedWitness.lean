import bench.tritonbench_g.chunk_gla_simple.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Host
noncomputable section
private def p : Shape := ⟨1,1,1,1,1,1⟩
private def vals : (IO.FP.io p).Inputs :=
  Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
    (Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
      (Fin.cases (fun _=>Ext.fin 0) (fun i=>i.elim0)))))
private def bounds (r : RegionName) : Nat :=
  if r ∈ (["q","k","v","h","g","o"] : List RegionName) then 1 else 0
private def initial : State Ext where
  mem := fun _ _ => .mk .real (.fin 0)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

theorem legal_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible p vals ∧
    StandardInputs (IO.FP.io p) vals ∧ (IO.FP.io p).InBounds bounds vals ∧
    (IO.FP.io p).InputCells vals initial ∧ FPGrid.programs p≠[] := by
  refine ⟨nearestExactSingle_admitsTable,by change 0 < 1; decide,?_,?_,?_,?_⟩
  · intro i j _
    change Fin 5 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r outside
      simp [bounds,IO.FP.io,ofMemory] at outside ⊢
      exact outside
    · intro i j _
      change Fin 5 at i
      fin_cases i <;> exact j.1.isLt
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change j.1.val*(1*1)+j.2.1.val*1+j.2.2.1.val<1
      simp [Fin.eq_zero]
    · intro i; exact i.elim0
  · intro i j _
    change Fin 5 at i
    fin_cases i <;> rfl
  · have q : FPGrid.Pid p := fun ax => ⟨0,by
      change Fin 3 at ax; fin_cases ax <;> decide⟩
    have h := FPGrid.mem_programs p q
    intro e
    rw [e] at h
    exact List.not_mem_nil h

#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP
