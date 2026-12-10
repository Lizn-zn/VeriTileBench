import bench.tritonbench_g.batched_vecmat_mult.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.BatchedVecmatMult
noncomputable section
set_option maxHeartbeats 3000000
set_option maxRecDepth 24000
private def p : Parameters := ⟨"A","B","O",1,1,1,1,1,1⟩
private def vals : (IO.FP.io p).Inputs := fun i j=>by
  have e : (IO.FP.io p).inputs[i].dtype=.fp32 := by
    change Fin 2 at i
    fin_cases i <;> rfl
  exact cast (congrArg (Value Ext) e.symm) (.fin 1)
private def bounds (r : RegionName) := if r="A"∨r="B"∨r="O" then 1 else 0
private def initial : State Ext where
  mem:=fun _ _=>Cell.mk .fp32 (.fin 1)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d

theorem legal_inputs : AdmitsTable nearestExactSingle ∧
    IO.FP.admissible p vals ∧ StandardInputs (IO.FP.io p) vals ∧
    (IO.FP.io p).InBounds bounds vals ∧ (IO.FP.io p).InputCells vals initial ∧
    SourceGraph.gridCount p=1 := by
  refine ⟨nearestExactSingle_admitsTable,by change ("A":RegionName)≠"O" ∧ ("B":RegionName)≠"O"; decide,?_,?_,?_,?_⟩
  · intro i j active
    change Fin 2 at i
    fin_cases i <;> change Bounded (.fin 1) <;> exact ⟨1,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro row h
      change row∉(["A","B","O"]:List RegionName) at h
      have ha : row≠"A" := fun e=>h (by rw [e]; decide)
      have hb : row≠"B" := fun e=>h (by rw [e]; decide)
      have ho : row≠"O" := fun e=>h (by rw [e]; decide)
      simp [bounds,ha,hb,ho]
    · intro i j active
      change Fin 2 at i
      fin_cases i
      · have h1 : j.1.val=0 := by have := j.1.isLt; change j.1.val<1 at this; omega
        have h2 : j.2.1.val=0 := by have := j.2.1.isLt; change j.2.1.val<1 at this; omega
        change j.1.val*1+j.2.1.val<1
        simp [h1,h2]
      · have h1 : j.1.val=0 := by have := j.1.isLt; change j.1.val<1 at this; omega
        have h2 : j.2.1.val=0 := by have := j.2.1.isLt; change j.2.1.val<1 at this; omega
        have h3 : j.2.2.1.val=0 := by have := j.2.2.1.isLt; change j.2.2.1.val<1 at this; omega
        change j.1.val*1*1+j.2.1.val*1+j.2.2.1.val<1
        simp [h1,h2,h3]
    · intro o j active
      change Fin 1 at o
      fin_cases o
      have h1 : j.1.val=0 := by have := j.1.isLt; change j.1.val<1 at this; omega
      have h2 : j.2.1.val=0 := by have := j.2.1.isLt; change j.2.1.val<1 at this; omega
      change j.1.val*1+j.2.1.val<1
      simp [h1,h2]
    · intro i; exact i.elim0
  · intro i j active
    change Fin 2 at i
    fin_cases i <;> rfl
  · decide
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.BatchedVecmatMult.RoundedFP
