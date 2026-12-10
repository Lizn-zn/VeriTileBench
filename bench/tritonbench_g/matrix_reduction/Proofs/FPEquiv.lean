import bench.tritonbench_g.matrix_reduction.FPEquiv
import bench.tritonbench_g.matrix_reduction.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Lemmas.IndexBounds.RowMajor
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.TritonBenchG.MatrixReduction.RoundedFP
open VeriTile Triton FP.Structural RoundedExt TypedSource FPCorrect
open scoped VeriTile.Spec
noncomputable section

specification equivalence (storage : Storage) (M N : Nat) (R : Rules) :
    original storage M N ≡[R] candidate storage M N := by
  have z : axis0 0 = fun _ => 0 := by funext a; simp [axis0]
  apply RoundedKernelPair.of_one_program R.assumptions (original storage M N) (candidate storage M N) rfl
    (kp := kernel storage "x" "out" N 1 1 M N)
    (kq := candidateKernel storage "x" "out" N 1 1 M N)
    (gp := {pids := fun _ => 0}) (gq := {pids := fun _ => 0})
  · simp [original, KernelLaunch.grid, z]
  · simp [candidate, KernelLaunch.grid, z]
  · intro A allowed vals dom bounds hb initial cells
    have inputs : (matrixReductionNativeIO A storage M N).InputBinding vals initial :=
      ProgramIO.InputCells.toInputBinding cells
    obtain ⟨sp,sq,a,b,ha,hb,out,fa,fb⟩ :=
      ProgramPair.equivalent A storage M N dom.1 vals trivial bounds hb initial inputs
    exact ⟨sp,sq,a,b,ha,hb,out,fa,fb⟩

theorem legal_inputs (storage : Storage) (M N : Nat) (hN : 0 < N) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io storage M N).Inputs,
      IO.FP.admissible storage M N vals ∧ StandardInputs (IO.FP.io storage M N) vals ∧
      ∃ bounds s, (IO.FP.io storage M N).InBounds bounds vals ∧
        (IO.FP.io storage M N).InputCells vals s := by
  classical
  let vals : (IO.FP.io storage M N).Inputs :=
    fun i _ => defaultValue (IO.FP.io storage M N).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk (ConcreteCorrect.channel storage).toTileDType
        (defaultValue (ConcreteCorrect.channel storage).toTileDType)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r = "x" then M*N else if r = "out" then M else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, hN, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 1 at i
    fin_cases i
    cases storage <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨?_, ?_, ?_, ?_⟩
    · intro r hr
      have hx : r ≠ "x" := by intro h; apply hr; simp [IO.FP.io, windows, matrixReductionNativeIO, h]
      have ho : r ≠ "out" := by intro h; apply hr; simp [IO.FP.io, windows, matrixReductionNativeIO, h]
      simp [bounds,hx,ho]
    · intro i j _
      change Fin 1 at i
      fin_cases i
      change j.1.val*N+j.2.1.val < M*N
      exact VeriTile.Bench.Lemmas.IndexBounds.row_major_lt (m := N) (n := M) j.1.isLt j.2.1.isLt
    · intro o j _
      change Fin 1 at o
      fin_cases o
      exact j.1.isLt
    · intro k; exact k.elim0
  · intro i j _
    change Fin 1 at i
    fin_cases i
    cases storage <;> rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.TritonBenchG.MatrixReduction.RoundedFP
