import bench.tritonbench_g.fused_activation.FPEquiv
import bench.tritonbench_g.fused_activation.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.Exact
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.FusedActivation.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

private def vals : (IO.FP.io 1 1).Inputs := fun i =>
  Fin.cases (fun _ => Ext.fin 0) (Fin.cases (fun _ => Ext.fin 1)
    (Fin.cases (fun _ => Ext.fin 0) (fun j => j.elim0))) i
private def initial : State Ext where
  mem := fun r _ => Cell.mk .real (if r="bias" then .fin 1 else .fin 0)
  regs := fun _ _ _ => none
  pids := axis0 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d
private def bounds (r : RegionName) := if r ∈ (IO.FP.io 1 1).buffers then 1 else 0

/-- The selected public IO declares `input` as writable, but the actual source writes
`x`. A genuine exact-table one-program execution violates the public frame.
This is a public-interface obstruction, not an output-inequality refutation. -/
theorem public_frame_obstruction :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ plans : Plans, ∃ xs : (IO.FP.io 1 1).Inputs,
      IO.FP.admissible 1 1 xs ∧ StandardInputs (IO.FP.io 1 1) xs ∧
      ∃ capacity s, (IO.FP.io 1 1).InBounds capacity xs ∧ (IO.FP.io 1 1).InputCells xs s ∧
      ∃ order, Serialization ((original 1 1 1 Bool.false).launches xs) order ∧
      ∃ final, runSchedule (runs order r plans) s=some final ∧ ¬ (IO.FP.io 1 1).Frame xs s final := by
  classical
  refine ⟨exact,exact_admitsTable,Exact.plans,vals,trivial,?_,bounds,initial,?_,?_,?_,?_,?_,?_,?_⟩
  · intro i j _; change Fin 3 at i; fin_cases i
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
    · exact ⟨1,rfl,by norm_num [standardBound]⟩
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 3 at i; fin_cases i <;> change Fin 1 × PUnit at j <;>
        have eq : j=(0,()) := Subsingleton.elim _ _ <;> subst j <;> decide
    · intro i j _; change Fin 1 at i; fin_cases i; change Fin 1 × PUnit at j
      have eq : j=(0,()) := Subsingleton.elim _ _; subst j; decide
    · intro i; exact i.elim0
  · intro i j _; change Fin 3 at i; fin_cases i <;> rfl
  · exact [(candidateKernel (parameters 1 1) 1 (1/2) Bool.false, { pids := axis0 0 })]
  · apply Serialization.listed
  · exact (execution Exact.back (parameters 1 1) 1 (1/2) Bool.false initial).val
  · change runSchedule [_] initial = some _
    rw [runSchedule_singleton]
    exact (execution Exact.back (parameters 1 1) 1 (1/2) Bool.false initial).property
  · intro hf
    have outside : (IO.FP.io 1 1).Outside vals "x" 0 := by
      constructor
      · intro i j _; change Fin 1 at i; fin_cases i; exact Or.inl (by decide)
      · intro i; exact i.elim0
    have h := hf "x" 0 outside
    rw [execution_memory,expected_cell] at h
    simp [parameters,initial,axis0,resultCell,scalar,Exact.back_literal,Exact.back_add,Exact.back_mul,Exact.back_load,
      Exact.back,FP.ScalarReduction.algebra,algebraOf,binaryExact,Rounding.apply,exact,Ext.maxNum,Ext.lt,Ext.add,Ext.mul] at h
#axiomsClean public_frame_obstruction
end
end VeriTile.Bench.Repairs.FusedActivation.RoundedFP
