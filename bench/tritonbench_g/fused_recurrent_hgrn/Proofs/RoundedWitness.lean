import bench.tritonbench_g.fused_recurrent_hgrn.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.FusedRecurrentHgrn.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
attribute [local instance] Classical.propDecidable
set_option maxHeartbeats 3000000
private abbrev io := IO.FP.io 1 1 1 1 1 Bool.true Bool.true Bool.true
private def vals : io.Inputs := fun i _=>defaultValue _
private def bounds (r : RegionName) : Nat := if r∈io.buffers then 1 else 0
private def initial : State Ext where
  mem:=fun _ _=>Cell.mk .real (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d
theorem legal_inputs : AdmitsTable nearestExactSingle ∧
    IO.FP.admissible 1 1 1 1 1 Bool.true Bool.true Bool.true vals ∧ StandardInputs io vals ∧
    io.InBounds bounds vals ∧ io.InputCells vals initial ∧ (IO.programs 1 1 1).length=1 := by
  refine ⟨nearestExactSingle_admitsTable,⟨by decide,by decide⟩,?_,?_,?_,by decide⟩
  · intro i j _
    change Fin 5 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r outside
      simp [bounds,outside]
    · intro i j _
      change Fin 5 at i
      fin_cases i
      all_goals first
        | change Fin 1 × Fin 1 × Fin 1 × PUnit at j
          rw [show j=(0,0,0,()) from Subsingleton.elim _ _]; decide
        | change Fin 1 × Fin 1 × PUnit at j
          rw [show j=(0,0,()) from Subsingleton.elim _ _]; decide
    · intro i j _
      change Fin 4 at i
      fin_cases i
      all_goals first
        | change Fin 1 × Fin 1 × Fin 1 × PUnit at j
          rw [show j=(0,0,0,()) from Subsingleton.elim _ _]; decide
        | change Fin 1 × Fin 1 × PUnit at j
          rw [show j=(0,0,()) from Subsingleton.elim _ _]; decide
    · intro i; exact i.elim0
  · intro i j _
    change Fin 5 at i
    fin_cases i <;> rfl
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.FusedRecurrentHgrn.RoundedFP
