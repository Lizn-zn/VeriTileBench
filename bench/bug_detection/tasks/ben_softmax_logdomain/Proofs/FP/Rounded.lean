import bench.bug_detection.tasks.ben_softmax_logdomain.Proofs.FP.ExtExecution
import bench.support.FP.Lemmas.LogDomainSoftmax.RoundedCerts
import bench.bug_detection.tasks.ben_softmax_logdomain.FPEquiv
import bench.support.FP.Lemmas.RMSDivision.Rounded
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Lemmas.LogDomainSoftmax.Rounded
set_option autoImplicit false
/-! `ben_softmax_logdomain` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Each row of `x` holds `0` in lane 0, `v = -73/256` in lanes 1–109 and
`-200` in the remaining lanes.

The row maximum is `0`. Lanes 1–109 exponentiate to `E = 12614734 · 2^-24`
(the fp32 rounding of `2^(v·c)`, with `c` the fp32 constant `log2 e`), lanes
beyond 109 to `0`, so the row sum is `s = 1 + 109·E`.

* The original stores `E / s` in lane 1. This lies just below the bf16
  midpoint `148.5 · 2^-14` and rounds to `148 · 2^-14 = 37/4096`.
* The candidate stores `exp(v - log s)`. `log s` rounds to
  `L = 9265887 · 2^-21`, and `2^((v - L)·c)` rounds to
  `Y = 9732097 · 2^-30`. This lies just above the same midpoint and rounds to
  `149 · 2^-14`. -/
namespace VeriTile.Bench.BugDetection.ben_softmax_logdomain.Rounded
open VeriTile.Bench.Lemmas.LogDomainSoftmax VeriTile.Bench.Lemmas.LogDomainSoftmax.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.BugDetection.ben_softmax_logdomain.RoundedExec VeriTile.Bench.Lemmas.LogDomainSoftmax.RoundedExec
open VeriTile.Bench.Lemmas.LogDomainSoftmax.RoundedCerts (E_bounds L_bounds Y_bounds)
open VeriTile.Bench.Lemmas.RMSDivision.Rounded (round_at)
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (tiny_zero back_exp_fin)
open VeriTile.Triton.FP.LogSoftmax (source)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000

/-! ### Scalar facts -/

/-! ### The witness -/

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (fun i => Fin.elim0 i)
  exact fun j => Ext.fin (xWord (j.1.val % 256))

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 4096 else 0

theorem bound (q : RegionName) (h : q ∈ (IO.FP.io Ext).buffers) : bounds q = 4096 := by
  simp [bounds, h]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    change TileIndex [16*256] at j
    change TileShape.linearIndex [16*256] j < bounds "x"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
      bound "x" (by simp [IO.FP.io, IO.core])] using j.1.isLt
  · intro o j _
    fin_cases o
    change TileIndex [16*256] at j
    change TileShape.linearIndex [16*256] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
      bound "out" (by simp [IO.FP.io, IO.core])] using j.1.isLt
  · intro s
    exact Fin.elim0 s

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  exact ⟨_, rfl, by unfold xWord; split_ifs <;> norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  change TileIndex [16*256] at j
  change start.mem "x" (TileShape.linearIndex [16*256] j) = Cell.mk .bf16 (Ext.fin (xWord (j.1.val % 256)))
  rw [show TileShape.linearIndex [16*256] j = j.1.val by simp [TileShape.linearIndex, TileShape.product]]
  rfl

/-! ### Row 0 -/

theorem result_value (candidate : Bool) :
    result back candidate 16 256 start (row0, lane1, PUnit.unit) =
      Ext.fin (if candidate then 149 / 16384 else 37 / 4096) := by
  show back.cast none .real .bf16 (output32 back candidate 16 256 start (row0, lane1, PUnit.unit)) = _
  cases candidate
  · show back.cast none .real .bf16 (back.binary (some .fp32) .real .div
      (exponent back 16 256 start (row0, lane1, PUnit.unit)) (totals back 16 256 start (row0, (0 : Fin 1), PUnit.unit))) = _
    rw [exponent_lane, total, back_div _ _ (by norm_num), back_store,
      show eWord lane1.val = Ev from by simp [eWord]]
    exact original_round
  · show back.cast none .real .bf16 (back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (center back 16 256 start (row0, lane1, PUnit.unit))
      (back.unary (some .fp32) .log (totals back 16 256 start (row0, (0 : Fin 1), PUnit.unit))))) = _
    rw [centered, total, back_log, if_neg (by norm_num), if_neg (by norm_num), L_value, back_sub,
      back_exp_fin]
    rw [show xWord lane1.val = v from by simp [xWord], Y_value, back_store, candidate_round]
    rfl

/-! ### Assembly -/

theorem original_source : Kernels.original = source Bool.false 16 256 := by rfl
theorem candidate_source : Kernels.candidate = source Bool.true 16 256 := by rfl

theorem cell (candidate : Bool) :
    (execution back candidate 16 256 start (by decide)).val.mem "out" 1 =
      Cell.mk .bf16 (Ext.fin (if candidate then 149 / 16384 else 37 / 4096)) := by
  have h := output_cell back candidate 16 256 start (by decide) (row0, lane1, PUnit.unit)
  simp only [offset] at h
  rw [h, result_value]

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 1 = Cell.mk .bf16 (Ext.fin (37 / 4096)))
    (hr : b.mem "out" 1 = Cell.mk .bf16 (Ext.fin (149 / 16384))) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨1, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨1, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 1) ≠ mapCell id (b.mem "out" 1)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  norm_num at values

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  refine ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start,
    (execution back Bool.false 16 256 start (by decide)).val, (execution back Bool.true 16 256 start (by decide)).val,
    in_bounds, input_cells, ?_, ?_, ?_, ?_, ⟨0, by decide⟩, (⟨1, by decide⟩, PUnit.unit), trivial,
    observed_ne _ _ (cell Bool.false) (cell Bool.true)⟩
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
    rw [original_source]
    exact safe back Bool.false 16 256 bounds (by rw [bound "x" (by simp [IO.FP.io, IO.core])])
      (by rw [bound "out" (by simp [IO.FP.io, IO.core])]) start (by decide)
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
    rw [candidate_source]
    exact safe back Bool.true 16 256 bounds (by rw [bound "x" (by simp [IO.FP.io, IO.core])])
      (by rw [bound "out" (by simp [IO.FP.io, IO.core])]) start (by decide)
  · rw [runSchedule_singleton]
    show run back Kernels.original.surfaceBody start = some _
    rw [original_source]
    exact (execution back Bool.false 16 256 start (by decide)).property
  · rw [runSchedule_singleton]
    show run back Kernels.candidate.surfaceBody start = some _
    rw [candidate_source]
    exact (execution back Bool.true 16 256 start (by decide)).property

#axiomsClean inequivalent
end
end VeriTile.Bench.BugDetection.ben_softmax_logdomain.Rounded

