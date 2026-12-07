import bench.support.FP.Lemmas.PackedLinear.Generic
import bench.bug_detection.tasks.swiglu__default.FPEquiv

/-! `swiglu__default` (two gate/up products versus one product against the
packed weight matrix, then reshape, transpose and split) is equivalent under
the rule table.

Every entry of a bf16 matrix product is computed from one row and one column,
along an accumulation plan that depends only on the inner length (here 2048).
Column `j` of the packed product therefore equals column `j` of the gate
product, and column `6144 + j` equals column `j` of the up product, under every
rounding and every plan. The rest of the two kernels is identical. -/
namespace VeriTile.Bench.BugDetection.swiglu__default.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open FP.DenseRoundtrip
open VeriTile.Bench.Lemmas
open VeriTile.Bench.Lemmas.PackedLinear.SourceGraph (originalSource candidateSource)
noncomputable section
set_option maxRecDepth 50000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem original_source : Kernels.original.surfaceBody = (originalSource 16).surfaceBody := rfl
theorem candidate_source : Kernels.candidate.surfaceBody = (candidateSource 16).surfaceBody := rfl

theorem equivalent : pair.Equivalent := by
  refine pair.equivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  intro r _ plans vals _ _ bounds boundedIO s _
  let M := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
  let E := EntryDot.roundedEntry r plans
  have hM : EntryDot.model M E = M := EntryDot.rounded_model r plans
  change (IO.FP.io Ext).InBounds bounds vals at boundedIO
  have hx : 32768 ≤ bounds "x" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [32768] (i,PUnit.unit) < bounds "x" := boundedIO.2.1 (0 : Fin 4) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using h
  have hg : 12582912 ≤ bounds "gate" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [12582912] (i,PUnit.unit) < bounds "gate" := boundedIO.2.1 (1 : Fin 4) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using h
  have hu : 12582912 ≤ bounds "up" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [12582912] (i,PUnit.unit) < bounds "up" := boundedIO.2.1 (2 : Fin 4) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using h
  have hd : 12582912 ≤ bounds "down" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [12582912] (i,PUnit.unit) < bounds "down" := boundedIO.2.1 (3 : Fin 4) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using h
  have hy : 32768 ≤ bounds "out" := bound_of_lanes fun i => by
    have h : TileShape.linearIndex [32768] (i,PUnit.unit) < bounds "out" := boundedIO.2.2.1 (0 : Fin 1) (i,PUnit.unit) trivial
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using h
  let seed := (job Kernels.original r plans).initial s
  have seedR : (job Kernels.candidate r plans).initial s = seed := rfl
  obtain ⟨left, runL⟩ := VeriTile.Bench.Lemmas.PackedLinear.Generic.originalExecution M E 16 seed
  obtain ⟨right, runR⟩ := VeriTile.Bench.Lemmas.PackedLinear.Generic.candidateExecution M E 16 seed
  have safeL := VeriTile.Bench.Lemmas.PackedLinear.Generic.original_safe M E 16 (by decide) bounds hx hg hu hd hy seed
  have safeR := VeriTile.Bench.Lemmas.PackedLinear.Generic.candidate_safe M E 16 (by decide) bounds hx hg hu hd hy seed
  have sameOut := VeriTile.Bench.Lemmas.PackedLinear.Generic.same_run M E 16 seed left right runL runR
  have frameL := VeriTile.Bench.Lemmas.PackedLinear.Generic.original_frame_run M E 16 seed left runL
  have frameR := VeriTile.Bench.Lemmas.PackedLinear.Generic.candidate_frame_run M E 16 seed right runR
  rw [hM] at runL runR safeL safeR
  refine ⟨?_,?_,left,right,?_,?_,?_,?_,?_⟩
  · rw [scheduleSafe_singleton]
    simpa [pair,job,Invocation.Safe,TraceSafe,original_source] using safeL
  · rw [scheduleSafe_singleton, Invocation.Safe, seedR]
    simpa [pair,job,TraceSafe,candidate_source] using safeR
  · rw [runSchedule_singleton]
    simpa [pair,job,Invocation.run,FP.Structural.exec,original_source] using runL
  · rw [runSchedule_singleton, Invocation.run, seedR]
    simpa [pair,job,FP.Structural.exec,candidate_source] using runR
  · intro o j _
    have ho : o = (0 : Fin 1) := Fin.eq_zero o
    subst o
    change mapCell id (left.mem "out" (TileShape.linearIndex [32768] j)) =
      mapCell id (right.mem "out" (TileShape.linearIndex [32768] j))
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using
      congrArg (mapCell id) (sameOut j.1)
  · intro q offset outside
    change (IO.FP.io Ext).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 32768) q "out" offset fun j => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [32768] (j,PUnit.unit) := outside.1 (0 : Fin 1) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using h
    exact (frameL q offset oy).trans (congrFun (congrFun (Invocation.initial_mem _ s) q) offset)
  · intro q offset outside
    change (IO.FP.io Ext).Outside vals q offset at outside
    have oy := outside_of_lanes (n := 32768) q "out" offset fun j => by
      have h : q ≠ "out" ∨ offset ≠ TileShape.linearIndex [32768] (j,PUnit.unit) := outside.1 (0 : Fin 1) (j,PUnit.unit) trivial
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero] using h
    exact (frameR q offset oy).trans (congrFun (congrFun (Invocation.initial_mem _ s) q) offset)

#axiomsClean equivalent
end
end VeriTile.Bench.BugDetection.swiglu__default.Rounded
