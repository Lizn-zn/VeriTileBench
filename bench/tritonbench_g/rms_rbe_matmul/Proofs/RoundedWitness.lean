import bench.tritonbench_g.rms_rbe_matmul.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.RmsRbeMatmul
noncomputable section

private def p : KernelSource.Parameters := ⟨1,1,1,64,0,Bool.false⟩
private def vals : (IO.FP.io Bool.false 1 p).Inputs :=
  Fin.cases (fun _=>Ext.fin 0) (Fin.cases (fun _=>Ext.fin 0)
    (Fin.cases (fun _=>Ext.fin 0) (fun i=>i.elim0)))
private def bounds (r : RegionName) : Nat :=
  if r∈(["X","W","RMS","OUT"] : List RegionName) then 1 else 0
private def initial : State Ext where
  mem := fun r _ => if r="X" then .mk .real (.fin 0) else .mk .fp16 (.fin 0)
  regs := fun _ _ _=>none
  pids := fun _=>0
  numPids := fun _=>1
  undef := fun d _ _=>defaultValue d

theorem legal_inputs :
    AdmitsTable nearestExactSingle ∧ IO.FP.admissible Bool.false 1 p vals ∧
    StandardInputs (IO.FP.io Bool.false 1 p) vals ∧
    (IO.FP.io Bool.false 1 p).InBounds bounds vals ∧
    (IO.FP.io Bool.false 1 p).InputCells vals initial ∧ KernelGrid.programs 1 p≠[] := by
  refine ⟨nearestExactSingle_admitsTable,trivial,?_,?_,?_,by decide⟩
  · intro i j _
    change Fin 3 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r outside
      simp [bounds,IO.FP.io,windows,PublicIO.io] at outside ⊢
      exact outside
    · intro i j _
      change Fin 3 at i
      fin_cases i
      · change j.1.val*(1*1)+j.2.1.val*1+j.2.2.1.val<1
        simp [Fin.eq_zero]
      · change j.2.1.val+j.1.val*1<1
        simp [Fin.eq_zero]
      · change j.1.val<1
        exact j.1.isLt
    · intro o j _
      change Fin 1 at o
      fin_cases o
      simp [p,IO.FP.io,windows,PublicIO.io,PublicIO.outputs,KernelSource.outputDType,bounds,Fin.eq_zero]
    · intro i; exact i.elim0
  · intro i j _
    change Fin 3 at i
    fin_cases i <;> rfl

#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
