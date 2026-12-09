import bench.bug_detection.tasks.ben_silu_x_sigmoid.FPEquiv
import bench.bug_detection.tasks.ben_silu_x_sigmoid.Proofs.FP.Expansion

/-! `ben_silu_x_sigmoid` is equivalent under every rounding.

Both kernels are written as Triton accepts them: the original as
`xf = x.to(tl.float32); y = xf * tl.sigmoid(xf)`, the candidate with the
sigmoid in its own register. They lower to the same tagged operations, so the
stored memory is equal for any primitive model (`Expansion.same_memory_any`);
only the extra register differs. No rounding law is used. -/
namespace VeriTile.Bench.BugDetection.ben_silu_x_sigmoid.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open VeriTile.Bench.BugDetection.ben_silu_x_sigmoid.Expansion
open VeriTile.Triton.FP.DenseRoundtrip (bound_of_lanes outside_of_lanes)
noncomputable section
set_option maxRecDepth 16000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem original_source : Kernels.original = originalSource "x" "out" 16 2048 := rfl
theorem candidate_source : Kernels.candidate = candidateSource "x" "out" 16 2048 := rfl

abbrev A (r : Rounding) (plans : Plans) : Algebra Ext :=
  FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

theorem run_pair (r : Rounding) (plans : Plans) (seed : State Ext) :
    ∃ l rr, FP.Structural.exec (A r plans) (originalSource "x" "out" 16 2048) seed = some l ∧
      FP.Structural.exec (A r plans) (candidateSource "x" "out" 16 2048) seed = some rr ∧
      l.mem = rr.mem ∧
      (∀ (q : RegionName) (off : Nat), (q ≠ "out" ∨ 16*2048 ≤ off) → l.mem q off = seed.mem q off ∧ rr.mem q off = seed.mem q off) :=
  ⟨_, _, (leftExecution (A r plans) "x" "out" 16 2048 seed).property,
    (rightExecution (A r plans) "x" "out" 16 2048 seed).property,
    same_memory_any (A r plans) "x" "out" 16 2048 seed,
    fun q off o => ⟨left_frame _ _ _ _ _ seed q off o, right_frame _ _ _ _ _ seed q off o⟩⟩

theorem lanes_outside {vals : (IO.FP.io Ext).Inputs} {q : RegionName} {offset : Nat}
    (outside : (IO.FP.io Ext).Outside vals q offset) : q ≠ "out" ∨ 16*2048 ≤ offset := by
  change (io Ext 16 2048 "x" "out").Outside vals q offset at outside
  exact outside_of_lanes (n := 16*2048) q "out" offset fun i => by
    have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [16*2048] (i,PUnit.unit) :=
      outside.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h

/-- The pair is equivalent under every rounding that admits the rule table
(the proof uses none of the table). -/
theorem equivalent : pair.Equivalent := by
  refine pair.equivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  intro r ok plans vals _ _ bounds bounded s _
  change (io Ext 16 2048 "x" "out").InBounds bounds vals at bounded
  have hx : 16*2048 ≤ bounds "x" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [16*2048] (i,PUnit.unit) < bounds "x" :=
      bounded.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  have hy : 16*2048 ≤ bounds "out" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [16*2048] (i,PUnit.unit) < bounds "out" :=
      bounded.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero] using h
  let seed := (job Kernels.original r plans).initial s
  have seedR : (job Kernels.candidate r plans).initial s = seed := rfl
  obtain ⟨left, right, runL, runR, memory, frames⟩ := run_pair r plans seed
  refine ⟨?_, ?_, left, right, ?_, ?_, ?_, ?_, ?_⟩
  · rw [scheduleSafe_singleton]
    simpa [pair, job, Invocation.Safe, TraceSafe, original_source] using
      left_safe (A r plans) "x" "out" 16 2048 bounds hx hy seed
  · rw [scheduleSafe_singleton, Invocation.Safe, seedR]
    simpa [pair, job, TraceSafe, candidate_source] using
      right_safe (A r plans) "x" "out" 16 2048 bounds hx hy seed
  · rw [runSchedule_singleton]
    simpa [pair, job, Invocation.run, original_source] using runL
  · rw [runSchedule_singleton, Invocation.run, seedR]
    simpa [pair, job, candidate_source] using runR
  · intro o j _
    let address := (IO.FP.io Ext).write o vals j
    let region := ((IO.FP.io Ext).outputs[o]).buf
    exact congrArg (mapCell id) (congrFun (congrFun memory region) address)
  · intro q off exterior
    exact (frames q off (lanes_outside exterior)).1.trans
      (congrFun (congrFun (Invocation.initial_mem _ s) q) off)
  · intro q off exterior
    exact (frames q off (lanes_outside exterior)).2.trans
      (congrFun (congrFun (Invocation.initial_mem _ s) q) off)

#axiomsClean equivalent
end
end VeriTile.Bench.BugDetection.ben_silu_x_sigmoid.Rounded
