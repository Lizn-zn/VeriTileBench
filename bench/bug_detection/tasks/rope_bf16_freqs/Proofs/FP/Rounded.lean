import bench.support.FP.Lemmas.RotaryAngle.RoundedNearest
import bench.support.FP.Lemmas.RotaryAngle.RoundedGeneric
import bench.bug_detection.tasks.rope_bf16_freqs.IO
import bench.bug_detection.tasks.rope_bf16_freqs.FPEquiv
import bench.support.FP.Lemmas.RotaryAngle.FreqSpan

/-! `rope_bf16_freqs` is inequivalent under the rule table. The counterexample keeps
fp32 arithmetic exact and rounds everything else to nearest. The input is one
in row 5, column 8 and zero elsewhere, so that cell of the output is the
bf16 cosine of its angle `5 · 10000^(-8/64)`. On the candidate, rounding the angle to bf16 moves it from `0.0103` above `π/2` to `0.0073` above, and next to `π/2` the cosine is minus that distance: the original stores at most `-5/512`, the candidate at least `-1/128`. -/
namespace VeriTile.Bench.BugDetection.rope_bf16_freqs.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.RotaryPair (offset direction)
open VeriTile.Triton.FP.RotaryPair.Nearest
open VeriTile.Triton.FP.RotaryPair (source)
open VeriTile.Triton.FP
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem original_source : Kernels.original = source .reference 256 16 := by rfl
theorem candidate_source : Kernels.candidate = source .bfAngle 256 16 := by rfl

/-- One in row 5, column 8; zero elsewhere. -/
def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (fun i => Fin.elim0 i)
  exact fun idx => Ext.fin (if idx.1.val = 648 then 1 else 0)

abbrev start : State Ext := spike 648

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 32768 else 0

theorem q_bound : bounds "q" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem out_bound : bounds "out" = 32768 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    change TileIndex [32768] at j
    change TileShape.linearIndex [32768] j < bounds "q"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,q_bound] using j.1.isLt
  · intro o j _
    fin_cases o
    change TileIndex [32768] at j
    change TileShape.linearIndex [32768] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,out_bound] using j.1.isLt
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  change TileIndex [32768] at j
  by_cases h : j.1.val = 648
  · exact ⟨1, by show Ext.fin (if j.1.val = 648 then 1 else 0) = _; rw [if_pos h], by norm_num [standardBound]⟩
  · exact ⟨0, by show Ext.fin (if j.1.val = 648 then 1 else 0) = _; rw [if_neg h], by norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  change TileIndex [32768] at j
  change (spike 648).mem "q" (TileShape.linearIndex [32768] j) =
    Cell.mk .bf16 (Ext.fin (if j.1.val = 648 then 1 else 0))
  simp only [spike, TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]

def left : State Ext := (RotaryPair.Generic.execution back .reference 256 16 start).val
def right : State Ext := (RotaryPair.Generic.execution back .bfAngle 256 16 start).val

theorem safe_left : ScheduleSafe bounds [job Kernels.original N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
  rw [original_source]
  exact RotaryPair.Generic.safe back _ 256 16 bounds (by rw [q_bound]) (by rw [out_bound]) start

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
  rw [candidate_source]
  exact RotaryPair.Generic.safe back _ 256 16 bounds (by rw [q_bound]) (by rw [out_bound]) start

theorem run_left : runSchedule [job Kernels.original N plans] start = some left := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody start = some left
  rw [original_source]; exact (RotaryPair.Generic.execution back .reference 256 16 start).property

theorem run_right : runSchedule [job Kernels.candidate N plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]; exact (RotaryPair.Generic.execution back .bfAngle 256 16 start).property

/-! ### The two angles -/

/-- The frequency of channel 8, `10000^(-8/64)`, to nine digits. -/
theorem freq : In (21731006609 / 68719476736) (5432751653 / 17179869184) (core 8) :=
  core_in 8 (by norm_num) (rep 53 (by norm_num) (21731006609) (-36) (by norm_num) (21731006609 / 68719476736) (by norm_num))
    (rep 53 (by norm_num) (5432751653) (-34) (by norm_num) (5432751653 / 17179869184) (by norm_num))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

theorem phase_left : ∃ θ : ℝ, RotaryPair.Generic.phase back .reference 16 5 8 = Ext.fin θ ∧
    (108655033045 / 68719476736) ≤ θ ∧ θ ≤ (27163758265 / 17179869184) := by
  obtain ⟨f, hf, l, u⟩ := freq
  have e : RotaryPair.Generic.frequency back .reference 8 = core 8 := rfl
  have p : (((5 % 16 + direction .reference : ℕ) : ℝ)) = 5 := by norm_num [direction]
  refine ⟨5 * f, ?_, by linarith, by linarith⟩
  simp only [RotaryPair.Generic.phase, e, hf, nat32, back_widen, back_mul, p]

theorem angle_round {f : ℝ} (l : (21731006609 / 68719476736) ≤ f) (u : f ≤ (5432751653 / 17179869184)) :
    nearestIn f8 (5 * f) = Ext.fin (101 / 64) := by
  have ea : roundP 8 (108655033045 / 68719476736) = (101 / 64) := (by
      have h := roundP_eval 8 (108655033045 / 68719476736) (0) (-7) (by norm_num) (by norm_num) (by norm_num) (202)
        (rne_unique _ _ (Or.inl (by rw [abs_lt]; constructor <;> norm_num)))
      rw [h]; norm_num)
  have eb : roundP 8 (27163758265 / 17179869184) = (101 / 64) := (by
      have h := roundP_eval 8 (27163758265 / 17179869184) (0) (-7) (by norm_num) (by norm_num) (by norm_num) (202)
        (rne_unique _ _ (Or.inl (by rw [abs_lt]; constructor <;> norm_num)))
      rw [h]; norm_num)
  rw [nearestIn_mid f8 _ (by rw [abs_of_pos (by linarith)]; norm_num; linarith)
    (by rw [abs_of_pos (by linarith)]; norm_num; linarith) (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin]),
    round_const (by norm_num) ea eb (by linarith) (by linarith)]

theorem phase_right : RotaryPair.Generic.phase back .bfAngle 16 5 8 = Ext.fin (101 / 64) := by
  obtain ⟨f, hf, l, u⟩ := freq
  have e : RotaryPair.Generic.frequency back .bfAngle 8 = core 8 := rfl
  have p : (((5 % 16 + direction .bfAngle : ℕ) : ℝ)) = 5 := by norm_num [direction]
  simp only [RotaryPair.Generic.phase, e, hf, nat32, back_widen, back_mul, p, narrow8, angle_round l u]

/-! ### The two stored values -/

theorem span_left : Span (-1 / 64) (-5 / 512) :=
  ⟨(rep 8 (by norm_num) (-1) (-6) (by norm_num) (-1 / 64) (by norm_num)), (rep 8 (by norm_num) (-5) (-9) (by norm_num) (-5 / 512) (by norm_num)),
    (rep 24 (by norm_num) (-1) (-6) (by norm_num) (-1 / 64) (by norm_num)), (rep 24 (by norm_num) (-5) (-9) (by norm_num) (-5 / 512) (by norm_num)),
    Or.inr ⟨by norm_num, by norm_num, by norm_num⟩⟩

alias span_right := VeriTile.Triton.FP.RotaryPair.Nearest.span_right

theorem left_value : In (-1 / 64) (-5 / 512) (RotaryPair.Generic.scalarResult back .reference 16 start 5 8) := by
  obtain ⟨θ, hθ, l, u⟩ := phase_left
  have c := cos_after θ 0 (1034233 / 100000000) (103428303 / 10000000000) (by norm_num) (by norm_num)
    (by have g := Real.pi_gt_d6; have l := Real.pi_lt_d6; push_cast; norm_num at g l ⊢; linarith)
    (by have g := Real.pi_gt_d6; have l := Real.pi_lt_d6; push_cast; norm_num at g l ⊢; linarith)
  exact pair_cell _ (Or.inl rfl) 16 _ 5 8 (by norm_num) θ hθ (input_hit 648 5 8 (by norm_num))
    (input_miss 648 5 (8 + 64) (by norm_num)) span_left (le_trans (by norm_num) c.1) (c.2.trans (by norm_num))

theorem right_value : In (-1 / 128) (-1 / 256) (RotaryPair.Generic.scalarResult back .bfAngle 16 start 5 8) := by
  have c := cos_after (101 / 64) 0 (14657 / 2000000) (7329 / 1000000) (by norm_num) (by norm_num)
    (by have g := Real.pi_gt_d6; have l := Real.pi_lt_d6; push_cast; norm_num at g l ⊢; linarith)
    (by have g := Real.pi_gt_d6; have l := Real.pi_lt_d6; push_cast; norm_num at g l ⊢; linarith)
  exact pair_cell _ (Or.inr rfl) 16 _ 5 8 (by norm_num) _ phase_right (input_hit 648 5 8 (by norm_num))
    (input_miss 648 5 (8 + 64) (by norm_num)) span_right (le_trans (by norm_num) c.1) (c.2.trans (by norm_num))

/-! ### Assembly -/

def spot : TileIndex [32768] := (⟨648, by decide⟩, PUnit.unit)

theorem left_cell : left.mem "out" 648 =
    Cell.mk .bf16 (RotaryPair.Generic.scalarResult back .reference 16 start 5 8) := by
  unfold left
  exact pair_out .reference 256 16 start ⟨5, by decide⟩ ⟨8, by decide⟩ 648 (by decide)

theorem right_cell : right.mem "out" 648 =
    Cell.mk .bf16 (RotaryPair.Generic.scalarResult back .bfAngle 16 start 5 8) := by
  unfold right
  exact pair_out .bfAngle 256 16 start ⟨5, by decide⟩ ⟨8, by decide⟩ 648 (by decide)

theorem observed_ne (a b : State Ext) (x y : Ext)
    (hl : a.mem "out" 648 = Cell.mk .bf16 x) (hr : b.mem "out" 648 = Cell.mk .bf16 y)
    (hx : In (-1 / 64) (-5 / 512) x) (hy : In (-1 / 128) (-1 / 256) y) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 648) ≠ mapCell id (b.mem "out" 648)
  rw [hl, hr]
  exact cells_ne hx hy (Or.inl (by norm_num))

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, spot, trivial, observed_ne left right _ _ left_cell right_cell left_value right_value⟩

end
end VeriTile.Bench.BugDetection.rope_bf16_freqs.Rounded
