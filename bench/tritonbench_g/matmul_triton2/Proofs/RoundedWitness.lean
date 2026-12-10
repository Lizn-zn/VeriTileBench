import bench.tritonbench_g.matmul_triton2.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.MatmulTriton2.KernelOnly.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision001
open VeriTile.Bench.Repairs.IntScaledMatmul.Revision001
noncomputable section
attribute [local instance] Classical.propDecidable
set_option maxHeartbeats 4000000
private def p : Core.Parameters := ⟨"A","B","C",1,1,1,1,1,1,1,1,1,1,1,2,1⟩
private def vals : (IO.FP.io p).Inputs := fun _ _=>defaultValue _
private def bounds (r : RegionName) : Nat := if r∈(IO.FP.io p).buffers then 1 else 0
private def initial : State Ext where
  mem:=fun _ _=>Cell.mk .real (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d
theorem legal_inputs : AdmitsTable nearestExactSingle ∧ IO.FP.admissible p vals ∧ StandardInputs (IO.FP.io p) vals ∧
    (IO.FP.io p).InBounds bounds vals ∧ (IO.FP.io p).InputCells vals initial ∧ Geometry.count (Core.geometry p)=1 := by
  refine ⟨nearestExactSingle_admitsTable,?_,?_,?_,?_,?_⟩
  · refine ⟨?_,?_,by decide,by decide,by decide⟩
    · constructor
      · intro name n member
        simp [KernelOnly.scalarParameters,p] at member
        rcases member with h | h | h | h | h | h | h | h | h <;> rcases h with ⟨_,rfl⟩ <;> decide
      all_goals decide
    · refine ⟨by decide,by decide,by decide,?_⟩
      intro a b _
      change Fin 1 × Fin 1 at a b
      exact Subsingleton.elim a b
  · intro i j active
    change Fin 2 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r outside
      simp [bounds,outside]
    · intro i j active
      change Fin 2 at i
      fin_cases i <;> (change Fin 1 × Fin 1 × PUnit at j; rw [show j=(0,0,()) from Subsingleton.elim _ _]; decide)
    · intro i j active
      change Fin 1 at i
      fin_cases i; change Fin 1 × Fin 1 × PUnit at j
      rw [show j=(0,0,()) from Subsingleton.elim _ _]; decide
    · intro i; exact i.elim0
  · intro i j active
    change Fin 2 at i
    fin_cases i <;> rfl
  · decide
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.MatmulTriton2.KernelOnly.RoundedFP
