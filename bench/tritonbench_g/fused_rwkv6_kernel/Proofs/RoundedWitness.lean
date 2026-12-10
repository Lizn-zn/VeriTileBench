import bench.tritonbench_g.fused_rwkv6_kernel.FPEquiv
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt FusedRwkv6Kernel
noncomputable section
attribute [local instance] Classical.propDecidable
set_option maxHeartbeats 3000000
set_option maxRecDepth 30000
private def c : Shape := ⟨1,1,1,1,1,1,1,1,1,Bool.true,Bool.true,Bool.false⟩
private def scale : Ext := .fin 1
private def vals : (IO.FP.io c scale).Inputs := fun _ _=>defaultValue _
private def bounds (r : RegionName) : Nat := if r∈(IO.FP.io c scale).buffers then 1 else 0
private def initial : State Ext where
  mem:=fun _ _=>Cell.mk .real (.fin 0)
  regs:=fun _ _ _=>none
  pids:=fun _=>0
  numPids:=fun _=>1
  undef:=fun d _ _=>defaultValue d
theorem legal_inputs : AdmitsTable nearestExactSingle ∧
    IO.FP.admissible c scale vals ∧ StandardInputs (IO.FP.io c scale) vals ∧
    (IO.FP.io c scale).InBounds bounds vals ∧ (IO.FP.io c scale).InputCells vals initial ∧
    Launches c ∧ (programs c).length=1 := by
  refine ⟨nearestExactSingle_admitsTable,?_,?_,?_,?_,?_,?_⟩
  · change Sizes c
    constructor <;> decide
  · intro i j active
    change Fin 6 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_,?_,?_,?_⟩
    · intro r outside
      simp [bounds,outside]
    · intro i j active
      change Fin 6 at i
      fin_cases i
      all_goals
        first
        | change (Fin 1 × Fin 1 × Fin 1 × PUnit) at j
          have eq : j=(0,0,0,()) := Subsingleton.elim _ _
          rw [eq]; decide
        | change (Fin 1 × Fin 1 × PUnit) at j
          have eq : j=(0,0,()) := Subsingleton.elim _ _
          rw [eq]; decide
    · intro o j active
      change Fin 2 at o
      fin_cases o
      · change (Fin 1 × Fin 1 × Fin 1 × Fin 1 × PUnit) at j
        have eq : j=(0,0,0,0,()) := Subsingleton.elim _ _
        rw [eq]; decide
      · change (Fin 1 × Fin 1 × Fin 1 × PUnit) at j
        have eq : j=(0,0,0,()) := Subsingleton.elim _ _
        rw [eq]; decide
    · intro i; exact i.elim0
  · intro i j active
    change Fin 6 at i
    fin_cases i <;> rfl
  · exact Or.inl (by decide)
  · decide
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP
