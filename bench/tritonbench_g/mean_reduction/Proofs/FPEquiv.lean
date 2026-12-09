import bench.tritonbench_g.mean_reduction.FPEquiv
import bench.tritonbench_g.mean_reduction.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.LaunchPermutation
import bench.support.FP.Rounded.Roundings

namespace VeriTile.Bench.Repairs.MeanReduction.RoundedFP
open VeriTile Triton FP.Structural RoundedExt MeanIO
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 6000000
set_option maxRecDepth 24000

private def prog (variant : Bool) (M N pid : Nat) : LaunchProgram :=
  programOf (invocation (fun _ => Exact.back) variant M N pid)
    (invocation (fun _ => Exact.back) variant M N pid).arguments

private theorem serialized (variant : Bool) (M N : Nat) (k : ComputeKernel)
    (order : List (ComputeKernel × LaunchProgram))
    (h : Serialization [.ofInvocations k ((List.range (gridSize M)).map
      (invocation (fun _ => Exact.back) variant M N))] order) :
    ∃ ids : List Nat, ids.Perm (List.range (gridSize M)) ∧ order = ids.map (fun pid => (k,prog variant M N pid)) := by
  exact serialization_mapped k (List.range (gridSize M)) (prog variant M N)
    (fun g => g.pids 0) (fun pid => by simp [prog,programOf,invocation]) order
    (by simpa [KernelLaunch.ofInvocations,prog,List.map_map] using h)

specification equivalence (M N : Nat) (R : Rules) : original M N ≡[R] candidate M N := by
  apply RoundedKernelPair.of_strict_launches R.assumptions (original M N) (candidate M N) rfl
  intro A allowed xs ys hxs hys vals dom bounds bounded initial cells
  obtain ⟨l,lp,le⟩ := serialized Bool.false M N (kernel M N) (xs vals) (hxs vals)
  obtain ⟨r,rp,re⟩ := serialized Bool.true M N (indexCommutedKernel M N) (ys vals) (hys vals)
  have ls : runsOn (xs vals) A = l.map (invocation (fun _ => A) Bool.false M N) := by
    rw [le]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,invocation]
  have rs : runsOn (ys vals) A = r.map (invocation (fun _ => A) Bool.true M N) := by
    rw [re]; simp [runsOn,List.map_map,Function.comp_def,prog,programOf,LaunchProgram.on,invocation]
  have il : (nativeIO (fun _ => A) Bool.false M N l).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  have ir : (nativeIO (fun _ => A) Bool.true M N r).InputBinding vals initial := ProgramIO.InputCells.toInputBinding cells
  obtain ⟨sl,a,ha,va,fa⟩ := native_implements (fun _ => A) Bool.false M N l lp vals trivial bounds bounded initial il
  obtain ⟨sr,b,hb,vb,fb⟩ := native_implements (fun _ => A) Bool.true M N r rp vals trivial bounds bounded initial ir
  refine ⟨?_,?_,a,b,?_,?_,?_,fa,fb⟩
  · change ScheduleSafe bounds (runsOn (xs vals) A) initial; rw [ls]; exact sl
  · change ScheduleSafe bounds (runsOn (ys vals) A) initial; rw [rs]; exact sr
  · change runSchedule (runsOn (xs vals) A) initial=some a; rw [ls]; exact ha
  · change runSchedule (runsOn (ys vals) A) initial=some b; rw [rs]; exact hb
  · intro o j active; exact (va o j active).trans (vb o j active).symm

theorem legal_inputs (M N : Nat) :
    ∃ r : Rounding, AdmitsTable r ∧ ∃ vals : (IO.FP.io M N).Inputs,
      IO.FP.admissible M N vals ∧ StandardInputs (IO.FP.io M N) vals ∧
      ∃ bounds s, (IO.FP.io M N).InBounds bounds vals ∧ (IO.FP.io M N).InputCells vals s := by
  classical
  let vals : (IO.FP.io M N).Inputs := fun i _ => defaultValue (IO.FP.io M N).inputs[i].dtype
  let s : State Ext :=
    { mem := fun _ _ => Cell.mk .real (.fin 0)
      regs := fun _ _ _ => none
      pids := fun _ => 0
      numPids := fun _ => 1
      undef := fun d _ _ => defaultValue d }
  let bounds (r : RegionName) := if r ∈ (IO.FP.io M N).buffers then M*N+M else 0
  refine ⟨nearestExactSingle,nearestExactSingle_admitsTable,vals,trivial,?_,bounds,s,?_,?_⟩
  · intro i j _; change Fin 1 at i; fin_cases i; exact ⟨0,rfl,by norm_num [standardBound]⟩
  · refine ⟨fun r h => if_neg h, ?_, ?_, ?_⟩
    · intro i j _; change Fin 1 at i; fin_cases i
      have h := (show TileIndex [M*N] from j).1.isLt
      change j.1.val < bounds "X"
      simp [bounds,IO.FP.io,ofMemory,memory]
      omega
    · intro i j _; change Fin 1 at i; fin_cases i
      have h := (show TileIndex [M] from j).1.isLt
      change j.1.val < bounds "Mean"
      simp [bounds,IO.FP.io,ofMemory,memory]
      omega
    · intro i; exact i.elim0
  · intro i j _; change Fin 1 at i; fin_cases i; rfl
#axiomsClean equivalence
#axiomsClean legal_inputs
end
end VeriTile.Bench.Repairs.MeanReduction.RoundedFP
