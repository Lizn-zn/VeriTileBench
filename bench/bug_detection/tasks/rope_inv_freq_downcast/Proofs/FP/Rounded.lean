import bench.support.FP.Lemmas.RotaryAngle.RoundedNearest
import bench.support.FP.Lemmas.RotaryAngle.RoundedGeneric
import bench.bug_detection.tasks.rope_inv_freq_downcast.IO
import bench.bug_detection.tasks.rope_inv_freq_downcast.FPEquiv
import bench.support.FP.Lemmas.RotaryAngle.FreqSpan

/-! `rope_inv_freq_downcast` is inequivalent under the rule table. The counterexample keeps
fp32 arithmetic exact and rounds everything else to nearest. The input is one
in row 43, column 23 and zero elsewhere, so that cell of the output is the
bf16 cosine of its angle `43 · 10000^(-23/64)`. On the candidate, rounding the frequency to bf16 moves the angle from just below `π/2` to just above, so the stored bf16 cosine changes sign. -/
namespace VeriTile.Bench.BugDetection.rope_inv_freq_downcast.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.RotaryPair (offset direction)
open VeriTile.Triton.FP.RotaryPair.Nearest
open VeriTile.Triton.FP.RotaryAngle (source)
open VeriTile.Triton.FP
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem original_source : Kernels.original = source .reference 1024 64 := by rfl
theorem candidate_source : Kernels.candidate = source .narrowFrequency 1024 64 := by rfl

/-- One in row 43, column 23; zero elsewhere. -/
def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (fun i => Fin.elim0 i)
  exact fun idx => Ext.fin (if idx.1.val = 5527 then 1 else 0)

abbrev start : State Ext := spike 5527

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 131072 else 0

theorem q_bound : bounds "q" = 131072 := by simp [bounds, IO.FP.io, IO.core]
theorem out_bound : bounds "out" = 131072 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    change TileIndex [131072] at j
    change TileShape.linearIndex [131072] j < bounds "q"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,q_bound] using j.1.isLt
  · intro o j _
    fin_cases o
    change TileIndex [131072] at j
    change TileShape.linearIndex [131072] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,out_bound] using j.1.isLt
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  change TileIndex [131072] at j
  by_cases h : j.1.val = 5527
  · exact ⟨1, by show Ext.fin (if j.1.val = 5527 then 1 else 0) = _; rw [if_pos h], by norm_num [standardBound]⟩
  · exact ⟨0, by show Ext.fin (if j.1.val = 5527 then 1 else 0) = _; rw [if_neg h], by norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  change TileIndex [131072] at j
  change (spike 5527).mem "q" (TileShape.linearIndex [131072] j) =
    Cell.mk .bf16 (Ext.fin (if j.1.val = 5527 then 1 else 0))
  simp only [spike, TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]

def left : State Ext := (RotaryAngle.Generic.execution back .reference 1024 64 start).val
def right : State Ext := (RotaryAngle.Generic.execution back .narrowFrequency 1024 64 start).val

theorem safe_left : ScheduleSafe bounds [job Kernels.original N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
  rw [original_source]
  exact RotaryAngle.Generic.safe back _ 1024 64 bounds (by rw [q_bound]) (by rw [out_bound]) start

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
  rw [candidate_source]
  exact RotaryAngle.Generic.safe back _ 1024 64 bounds (by rw [q_bound]) (by rw [out_bound]) start

theorem run_left : runSchedule [job Kernels.original N plans] start = some left := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody start = some left
  rw [original_source]; exact (RotaryAngle.Generic.execution back .reference 1024 64 start).property

theorem run_right : runSchedule [job Kernels.candidate N plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]; exact (RotaryAngle.Generic.execution back .narrowFrequency 1024 64 start).property

/-! ### The two angles -/

/-- The frequency of channel 23, `10000^(-23/64)`, to nine digits. -/
theorem freq : In (2509457493 / 68719476736) (313682187 / 8589934592) (core 23) :=
  core_in 23 (by norm_num) (rep 53 (by norm_num) (2509457493) (-36) (by norm_num) (2509457493 / 68719476736) (by norm_num))
    (rep 53 (by norm_num) (313682187) (-33) (by norm_num) (313682187 / 8589934592) (by norm_num))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

theorem phase_left : ∃ θ : ℝ, RotaryAngle.Generic.phase back .reference 64 43 23 = Ext.fin θ ∧
    (107906672199 / 68719476736) ≤ θ ∧ θ ≤ (13488334041 / 8589934592) := by
  obtain ⟨f, hf, l, u⟩ := freq
  have e : RotaryAngle.Generic.frequency back .reference 23 = core 23 := rfl
  have p : (((43 % 64 : ℕ) : ℝ)) = 43 := by norm_num [direction]
  refine ⟨43 * f, ?_, by linarith, by linarith⟩
  simp only [RotaryAngle.Generic.phase, e, hf, nat32, back_widen, back_mul, p]

theorem freq_round {f : ℝ} (l : (2509457493 / 68719476736) ≤ f) (u : f ≤ (313682187 / 8589934592)) :
    nearestIn f8 f = Ext.fin (75 / 2048) := by
  have ea : roundP 8 (2509457493 / 68719476736) = (75 / 2048) := (by
      have h := roundP_eval 8 (2509457493 / 68719476736) (-5) (-12) (by norm_num) (by norm_num) (by norm_num) (150)
        (rne_unique _ _ (Or.inl (by rw [abs_lt]; constructor <;> norm_num)))
      rw [h]; norm_num)
  have eb : roundP 8 (313682187 / 8589934592) = (75 / 2048) := (by
      have h := roundP_eval 8 (313682187 / 8589934592) (-5) (-12) (by norm_num) (by norm_num) (by norm_num) (150)
        (rne_unique _ _ (Or.inl (by rw [abs_lt]; constructor <;> norm_num)))
      rw [h]; norm_num)
  rw [nearestIn_mid f8 _ (by rw [abs_of_pos (by linarith)]; norm_num; linarith)
    (by rw [abs_of_pos (by linarith)]; norm_num; linarith) (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin]),
    round_const (by norm_num) ea eb l u]

theorem phase_right : RotaryAngle.Generic.phase back .narrowFrequency 64 43 23 = Ext.fin (43 * (75 / 2048)) := by
  obtain ⟨f, hf, l, u⟩ := freq
  have e : RotaryAngle.Generic.frequency back .narrowFrequency 23 =
      back.cast (some .fp32) .bf16 .real (back.cast (some .fp32) .real .bf16 (core 23)) := rfl
  have p : (((43 % 64 : ℕ) : ℝ)) = 43 := by norm_num
  simp only [RotaryAngle.Generic.phase, e, hf, nat32, back_widen, back_mul, p, narrow8, freq_round l u]

/-! ### The two stored values -/

theorem span_left : Span (1 / 2048) (1 / 1024) :=
  ⟨(rep 8 (by norm_num) (1) (-11) (by norm_num) (1 / 2048) (by norm_num)), (rep 8 (by norm_num) (1) (-10) (by norm_num) (1 / 1024) (by norm_num)),
    (rep 24 (by norm_num) (1) (-11) (by norm_num) (1 / 2048) (by norm_num)), (rep 24 (by norm_num) (1) (-10) (by norm_num) (1 / 1024) (by norm_num)),
    Or.inl ⟨by norm_num, by norm_num, by norm_num⟩⟩

alias span_right := VeriTile.Triton.FP.RotaryPair.Nearest.span_right

theorem left_value : In (1 / 2048) (1 / 1024) (RotaryAngle.Generic.scalarResult back .reference 64 start 43 23) := by
  obtain ⟨θ, hθ, l, u⟩ := phase_left
  have c := cos_before θ 0 (5472517 / 10000000000) (171173 / 312500000) (by norm_num) (by norm_num)
    (by have g := Real.pi_gt_d6; have l := Real.pi_lt_d6; push_cast; norm_num at g l ⊢; linarith)
    (by have g := Real.pi_gt_d6; have l := Real.pi_lt_d6; push_cast; norm_num at g l ⊢; linarith)
  exact angle_cell _ 64 _ 43 23 (by norm_num) θ hθ (input_hit 5527 43 23 (by norm_num))
    (input_miss 5527 43 (23 + 64) (by norm_num)) span_left (le_trans (by norm_num) c.1) (c.2.trans (by norm_num))

theorem right_value : In (-1 / 128) (-1 / 256) (RotaryAngle.Generic.scalarResult back .narrowFrequency 64 start 43 23) := by
  have c := cos_after (43 * (75 / 2048)) 0 (1222041 / 312500000) (39110313 / 10000000000) (by norm_num) (by norm_num)
    (by have g := Real.pi_gt_d6; have l := Real.pi_lt_d6; push_cast; norm_num at g l ⊢; linarith)
    (by have g := Real.pi_gt_d6; have l := Real.pi_lt_d6; push_cast; norm_num at g l ⊢; linarith)
  exact angle_cell _ 64 _ 43 23 (by norm_num) _ phase_right (input_hit 5527 43 23 (by norm_num))
    (input_miss 5527 43 (23 + 64) (by norm_num)) span_right (le_trans (by norm_num) c.1) (c.2.trans (by norm_num))

/-! ### Assembly -/

def spot : TileIndex [131072] := (⟨5527, by decide⟩, PUnit.unit)

theorem left_cell : left.mem "out" 5527 =
    Cell.mk .bf16 (RotaryAngle.Generic.scalarResult back .reference 64 start 43 23) := by
  unfold left
  exact angle_out .reference 1024 64 start ⟨43, by decide⟩ ⟨23, by decide⟩ 5527 (by decide)

theorem right_cell : right.mem "out" 5527 =
    Cell.mk .bf16 (RotaryAngle.Generic.scalarResult back .narrowFrequency 64 start 43 23) := by
  unfold right
  exact angle_out .narrowFrequency 1024 64 start ⟨43, by decide⟩ ⟨23, by decide⟩ 5527 (by decide)

theorem observed_ne (a b : State Ext) (x y : Ext)
    (hl : a.mem "out" 5527 = Cell.mk .bf16 x) (hr : b.mem "out" 5527 = Cell.mk .bf16 y)
    (hx : In (1 / 2048) (1 / 1024) x) (hy : In (-1 / 128) (-1 / 256) y) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 5527) ≠ mapCell id (b.mem "out" 5527)
  rw [hl, hr]
  exact cells_ne hx hy (Or.inr (by norm_num))

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, spot, trivial, observed_ne left right _ _ left_cell right_cell left_value right_value⟩

end
end VeriTile.Bench.BugDetection.rope_inv_freq_downcast.Rounded
