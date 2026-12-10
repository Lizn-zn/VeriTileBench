import bench.tritonbench_g.bmm_optimized.FPEquiv
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt BmmOptimized
noncomputable section
set_option maxHeartbeats 3000000
set_option maxRecDepth 30000

private def shape : Shape := ⟨1,1,1,1⟩
private def cfg : Config := ⟨.t32x32,Bool.false⟩
private def vals : (IO.FP.io shape cfg).Inputs := fun i j => by
  have e : (IO.FP.io shape cfg).inputs[i].dtype=.real := by
    change Fin 2 at i
    fin_cases i <;> rfl
  exact cast (congrArg (Value Ext) e.symm) (.fin 1)
private def bounds (r : RegionName) := if r="A"∨r="B"∨r="O" then 1 else 0
private def initial : State Ext where
  mem:=fun _ _=>Cell.mk .real (.fin 1)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

theorem legal_inputs : AdmitsTable nearestExactSingle ∧
    IO.FP.admissible shape cfg vals ∧ StandardInputs (IO.FP.io shape cfg) vals ∧
    (IO.FP.io shape cfg).InBounds bounds vals ∧ (IO.FP.io shape cfg).InputCells vals initial ∧
    (programs shape cfg).length=1 := by
  refine ⟨nearestExactSingle_admitsTable,trivial,?_,?_,?_,?_⟩
  · intro i j active
    change Fin 2 at i
    fin_cases i <;> change Bounded (.fin 1) <;> exact ⟨1,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r h
      change r∉(["A","B","O"]:List RegionName) at h
      have ha : r≠"A" := fun e=>h (by rw [e]; decide)
      have hb : r≠"B" := fun e=>h (by rw [e]; decide)
      have ho : r≠"O" := fun e=>h (by rw [e]; decide)
      simp [bounds,ha,hb,ho]
    · intro i j active
      change Fin 2 at i
      fin_cases i <;> exact j.1.isLt
    · intro o j active
      change Fin 1 at o
      fin_cases o
      exact j.1.isLt
    · intro i; exact i.elim0
  · intro i j active
    change Fin 2 at i
    fin_cases i <;> rfl
  · decide

#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
