import bench.tritonbench_g.kcache_copy_triton.FPEquiv
import bench.tritonbench_g.kcache_copy_triton.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.KcacheCopyTriton.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

/-- The two actual single-program launches carry the same arbitrary program
IDs. CopyIO.equivalent proves safety, complete cell observations and the
frame using the actual supplied backend, even for colliding destinations. -/
specification equivalence (p : Source.Parameters) (ids : Nat → Nat) (R : Rules) :
    original p ids ≡[R] candidate p ids := by
  apply RoundedKernelPair.of_one_program R.assumptions (original p ids) (candidate p ids) rfl rfl rfl
  intro M allowed vals dom bounds hb initial cells
  have inputs : (CopyIO.io M Bool.false p ids).InputBinding vals initial := by
    exact ProgramIO.InputCells.toInputBinding cells
  obtain ⟨sp,sq,a,b,ha,hb,out,fa,fb⟩ :=
    CopyIO.equivalent M p ids vals trivial bounds hb initial inputs
  exact ⟨sp,sq,a,b,ha,hb,out,fa,fb⟩

private def witnessParameters : Source.Parameters where
  K := "K"
  KCache := "KCache"
  blockTables := ⟨"blocks"⟩
  lengths := ⟨"lengths"⟩
  n := 1
  strideKt := 1
  strideKh := 1
  strideKd := 1
  strideKcb := 1
  strideKch := 1
  strideKcsplit := 1
  strideKcs := 1
  strideBts := 1
  strideBtb := 1
  blockSize := 1
  width := 1

/-- The model is inhabited for real distinct regions and a one-lane cache row. -/
theorem legal_inputs :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io witnessParameters (fun _ => 0)).Inputs,
      IO.FP.admissible witnessParameters (fun _ => 0) vals ∧
        StandardInputs (IO.FP.io witnessParameters (fun _ => 0)) vals ∧
      ∃ bounds s, (IO.FP.io witnessParameters (fun _ => 0)).InBounds bounds vals ∧
        (IO.FP.io witnessParameters (fun _ => 0)).InputCells vals s := by
  classical
  let vals : (IO.FP.io witnessParameters (fun _ => 0)).Inputs :=
    fun i => Fin.cases (fun _ => (1 : Int)) (Fin.cases (fun _ => (0 : Int))
      (Fin.cases (fun _ => Ext.fin 0) (fun i => i.elim0))) i
  let s : State Ext :=
    { mem := fun r _ => if r = "lengths" then Cell.mk .int 1
        else if r = "blocks" then Cell.mk .int 0 else Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io witnessParameters (fun _ => 0)).buffers then 1 else 0
  refine ⟨nearestExactSingle, nearestExactSingle_admitsTable, vals, trivial, ?_, bounds, s, ?_, ?_⟩
  · intro i j _
    change Fin 3 at i
    fin_cases i
    · trivial
    · trivial
    · exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 3 at i
      fin_cases i
      · change 0 < 1; decide
      · change CopyIO.tableIndex witnessParameters (fun _ => 0) 1 < 1
        decide
      · change CopyIO.inputIndex witnessParameters (fun _ => 0) j < 1
        simpa [CopyIO.inputIndex,witnessParameters] using j.1.isLt
    · intro o j _
      change Fin 1 at o
      fin_cases o
      change CopyIO.outputIndex witnessParameters (fun _ => 0) 1 0 j < 1
      simpa [CopyIO.outputIndex,CopyIO.position,CopyIO.sequenceIndex,witnessParameters] using j.1.isLt
    · intro k; exact k.elim0
  · intro i j _
    change Fin 3 at i
    fin_cases i <;> rfl

#axiomsClean legal_inputs
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.KcacheCopyTriton.RoundedFP
