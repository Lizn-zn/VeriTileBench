import bench.tritonbench_g.nested_loops_processing.FPEquiv
import bench.tritonbench_g.nested_loops_processing.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.NestedLoopsProcessing.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

/-- The public pair has one launch with its existing setPids=false invocation.
The complete exact-cell initialization, typed observations, safety and frame
are reused from IOProof.equivalent without changing the execution backend. -/
specification equivalence (rows cols : Nat) (R : Rules) :
    original rows cols ≡[R] candidate rows cols := by
  apply RoundedKernelPair.of_one_program R.assumptions (original rows cols) (candidate rows cols) rfl rfl rfl
  intro M allowed vals dom bounds hb initial cells
  obtain ⟨sp,sq,a,b,ha,hb,out,fa,fb⟩ :=
    IOProof.equivalent M rows cols dom.1.1 vals dom.1.2 bounds hb initial cells
  exact ⟨sp,sq,a,b,ha,hb,out,fa,fb⟩

theorem legal_inputs (rows cols : Nat) (positive : 0 < rows*cols) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io rows cols).Inputs,
      IO.FP.admissible rows cols vals ∧ StandardInputs (IO.FP.io rows cols) vals ∧
      ∃ bounds s, (IO.FP.io rows cols).InBounds bounds vals ∧
        (IO.FP.io rows cols).InputCells vals s := by
  classical
  let vals : (IO.FP.io rows cols).Inputs :=
    fun i => Fin.cases (fun j => signedValue (arangeWord j.1.val))
      (Fin.cases (fun _ => (0 : Int)) (fun i => i.elim0)) i
  let s : State Ext :=
    { mem := fun r o => Cell.mk .int (if r = "input" then signedValue (arangeWord o) else 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io rows cols).buffers then rows*cols else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, ⟨positive,by constructor <;> intro j <;> rfl⟩, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> trivial
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 2 at i
      fin_cases i <;> exact j.1.isLt
    · intro o j _
      change Fin 1 at o
      fin_cases o
      exact j.1.isLt
    · intro k; exact k.elim0
  · intro i j _
    change Fin 2 at i
    fin_cases i <;> rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.NestedLoopsProcessing.RoundedFP
