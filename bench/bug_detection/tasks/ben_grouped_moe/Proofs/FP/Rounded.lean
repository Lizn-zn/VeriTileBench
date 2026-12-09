import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GSourceGraph
import bench.bug_detection.tasks.ben_grouped_moe.FPEquiv
import bench.support.FP.Lemmas.MoETopKRenorm.Rounded

/-! `ben_grouped_moe` is inequivalent under the rule table. The counterexample
runs in the backend that keeps fp32 arithmetic exact and rounds every bf16
value to nearest, so the difference is one of accumulation order alone.

Only expert 5 has a nonzero router weight (`1024` on hidden unit 0), so every
token scores `1` on expert 5 and `1/2` elsewhere, and selects experts
`5, 0, 1, 2, 3, 4` in slot order with weights `207/256` then `207/512`. All
experts have gate and up weight `1` on the first units; the down weights make
the weighted contributions `1` for expert 5, `2^-8` for experts 0 and 1, and
`0` for experts 2–4.

The original adds them per token in slot order: `0 + 1 = 1`, then
`1 + 2^-8` is a tie that rounds to the even `1`, twice. It stores `1`. The
candidate adds them per expert in index order: `2^-8 + 2^-8 = 2^-7`, then
`2^-7 + 1 = 129/128`, which bf16 represents exactly. It stores `129/128`. -/
namespace VeriTile.Bench.BugDetection.ben_grouped_moe.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile.Triton.FP.GroupedMoE.OnG
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem bounded_real (y : ℝ) (h : |y| ≤ standardBound) : Bounded (Ext.fin y) := ⟨y, rfl, h⟩

alias bounded_zero := VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded.bounded_zero
alias bounded_one := VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded.bounded_one

theorem bounded_x (off : Nat) : Bounded (xWord off) := by
  unfold xWord; split_ifs
  · exact bounded_one
  · exact bounded_zero

theorem bounded_router (off : Nat) : Bounded (routerWord off) := by
  unfold routerWord; split_ifs
  · exact bounded_real 1024 (by norm_num [standardBound])
  · exact bounded_zero

theorem bounded_gate (off : Nat) : Bounded (gateWord off) := by
  unfold gateWord; split_ifs
  · exact bounded_one
  · exact bounded_zero

theorem bounded_down (off : Nat) : Bounded (downWord off) := by
  unfold downWord downReal; split_ifs
  · exact bounded_real (27/16) (by norm_num [standardBound])
  · exact bounded_real (27/2048) (by norm_num [standardBound])
  · exact bounded_zero
  · exact bounded_zero

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact bounded_x _
  · exact bounded_router _
  · exact bounded_gate _
  · exact bounded_gate _
  · exact bounded_down _
  · exact bounded_zero
  · exact bounded_zero
  · exact bounded_zero

theorem outputs_differ : (1 : ℝ) ≠ 129/128 := by norm_num

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin (129/128))) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  exact outputs_differ values

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨safeLeft, safeRight, left, right, runLeft, runRight, cellLeft, cellRight⟩ := executions
  exact ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, witnessState, left, right,
    bounded, witness_typed, safeLeft, safeRight, runLeft, runRight,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right cellLeft cellRight⟩

#axiomsClean inequivalent
end
end VeriTile.Bench.BugDetection.ben_grouped_moe.Rounded
