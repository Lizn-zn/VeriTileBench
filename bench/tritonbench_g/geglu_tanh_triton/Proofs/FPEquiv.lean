import bench.tritonbench_g.geglu_tanh_triton.FPEquiv
import bench.tritonbench_g.geglu_tanh_triton.Proofs.PublicIO
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.GegluTanhTriton.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

private def prog (backward : Bool) (count row : Nat) : LaunchProgram :=
  programOf (IO.launch Exact.back Bool.false backward count row)

private theorem serialized_rows (backward : Bool) (count : Nat) (k : ComputeKernel)
    (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofJobs k (jobs backward count)] order) :
    ∃ ids : List Nat, ids.Perm (List.range (Grid.grid count)) ∧
      order = ids.map (fun row => (k,prog backward count row)) := by
  exact serialization_mapped k (List.range (Grid.grid count)) (prog backward count)
    (fun g => g.pids 0) (fun row => by simp [prog,programOf,IO.launch]) order
    (by simpa [KernelLaunch.ofJobs,jobs,prog,List.map_map] using h)

specification equivalence (backward : Bool) (count : Nat) (R : Rules) :
    original backward count ≡[R] candidate backward count := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original backward count) (candidate backward count) rfl
  intro M allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨leftRows,leftPerm,leftEq⟩ := serialized_rows backward count (source backward 128 count) (xs vals) (hxs vals)
  obtain ⟨rightRows,rightPerm,rightEq⟩ := serialized_rows backward count (indexCommutedSource backward 128 count) (ys vals) (hys vals)
  have leftSchedule : runsOn (xs vals) M = leftRows.map (IO.launch M Bool.false backward count) := by
    rw [leftEq]
    simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,IO.launch,selectedSource]
  have rightSchedule : runsOn (ys vals) M = rightRows.map (IO.launch M Bool.true backward count) := by
    rw [rightEq]
    simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,IO.launch,selectedSource]
  have bl : (IO.program M Bool.false backward count leftRows id id).InBounds bounds vals := bounded
  have br : (IO.program M Bool.true backward count rightRows id id).InBounds bounds vals := bounded
  have il : (IO.program M Bool.false backward count leftRows id id).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (IO.program M Bool.true backward count rightRows id id).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨ls,a,ha,va,fa⟩ := PublicIO.implements M Bool.false backward count leftRows leftPerm id id (Tile.scalar M) (fun _ _ _ _ => rfl) vals trivial bounds bl initial il
  obtain ⟨rs,b,hb,vb,fb⟩ := PublicIO.implements M Bool.true backward count rightRows rightPerm id id (Tile.scalar M) (fun _ _ _ _ => rfl) vals trivial bounds br initial ir
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) M) initial
    rw [leftSchedule]; exact ls
  · change ScheduleSafe bounds (runsOn (ys vals) M) initial
    rw [rightSchedule]; exact rs
  · change runSchedule (runsOn (xs vals) M) initial=some a
    rw [leftSchedule]; exact ha
  · change runSchedule (runsOn (ys vals) M) initial=some b
    rw [rightSchedule]; exact hb
  · intro o j active
    exact (va o j active).trans (vb o j active).symm

theorem legal_inputs (backward : Bool) (count : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io backward count).Inputs,
      IO.FP.admissible backward count vals ∧ StandardInputs (IO.FP.io backward count) vals ∧
      ∃ bounds s, (IO.FP.io backward count).InBounds bounds vals ∧ (IO.FP.io backward count).InputCells vals s := by
  classical
  let vals : (IO.FP.io backward count).Inputs := fun i _ => defaultValue (IO.FP.io backward count).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io backward count).buffers then count else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j _
    change Fin 3 at i
    fin_cases i <;> exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _
      change Fin 3 at i
      fin_cases i <;> exact (show TileIndex [count] from j).1.isLt
    · intro i j _
      change Fin 3 at i
      fin_cases i <;> exact (show TileIndex [count] from j).1.isLt
    · intro i; exact i.elim0
  · intro i j _
    change Fin 3 at i
    fin_cases i <;> rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.GegluTanhTriton.RoundedFP
