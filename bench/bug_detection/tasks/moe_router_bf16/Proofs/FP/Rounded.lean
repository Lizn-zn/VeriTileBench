import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.CRun
import bench.bug_detection.tasks.moe_router_bf16.FPEquiv
import bench.support.FP.Lemmas.MoETopKRenorm.Rounded
import bench.support.FP.Lemmas.MoETopKRenorm.RoundedWords

/-! `moe_router_bf16` is inequivalent under the rule table. The counterexample
runs in the backend that keeps fp32 arithmetic exact and rounds every bf16
value to nearest, so the difference is one of precision alone.

The router is zero, so every routing score is `1/2` in both kernels and each
token selects experts 0 to 5. The original normalises and scales the scores in
fp32 and rounds once: its weight is `241/512`. The candidate sums, divides and
scales in bf16: the quotient rounds to `171/1024`, the scale `2.826` to
`181/64`, and their product to `121/256`. Only expert 0 has nonzero weights;
its output in column 0 is `187/256`, the bf16 value of `silu(1)`. Weighted and
rounded, the original stores `11/32` and the candidate `177/512`. -/
namespace VeriTile.Bench.BugDetection.moe_router_bf16.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile.Triton.FP.MoETopKRenorm.OnN.Cand (executions launch)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

alias bounded_zero := VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded.bounded_zero
alias bounded_one := VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded.bounded_one

alias bounded_x := VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded.bounded_x_onN

theorem bounded_single (off : Nat) : Bounded (singleWord one16 off) := by
  unfold singleWord; split_ifs
  · exact bounded_one
  · exact bounded_zero

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact bounded_x _
  · exact bounded_zero
  · exact bounded_single _
  · exact bounded_single _
  · exact bounded_single _
  · exact bounded_zero
  · exact bounded_zero
  · exact bounded_zero

theorem outputs_differ : outReal Bool.false ≠ outReal Bool.true := by
  simp only [outReal, Bool.false_eq_true, if_false, if_true]
  norm_num

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (out16 Bool.false))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (out16 Bool.true)) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read, out16] at values
  injection values with values
  exact outputs_differ values

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨safeLeft, safeRight, left, right, runLeft, runRight, cellLeft, cellRight⟩ := executions
  exact ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, witnessState, left, right,
    bounded, witness_typed, safeLeft, safeRight, runLeft, runRight,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right cellLeft cellRight⟩

end
end VeriTile.Bench.BugDetection.moe_router_bf16.Rounded
