import bench.support.FP.Lemmas.RotaryAngle.RoundedNearest
import bench.support.FP.Lemmas.RotaryAngle.RoundedGeneric
import bench.bug_detection.tasks.rope_fp16_angles.IO
import bench.bug_detection.tasks.rope_fp16_angles.FPEquiv

/-! `rope_fp16_angles` is inequivalent under the rule table. The counterexample keeps
fp32 arithmetic exact and rounds everything else to nearest. The input is one
in row 51, column 13 and zero elsewhere, so that cell of the output is the
bf16 cosine of its angle `51 · 10000^(-13/64)`. On the candidate, rounding the angle to fp16 moves it from just below `5π/2` to just above, so the stored bf16 cosine changes sign. -/
namespace VeriTile.Bench.BugDetection.rope_fp16_angles.Rounded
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
theorem candidate_source : Kernels.candidate = source .halfAngle 1024 64 := by rfl

/-- One in row 51, column 13; zero elsewhere. -/
def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (fun i => Fin.elim0 i)
  exact fun idx => Ext.fin (if idx.1.val = 6541 then 1 else 0)

abbrev start : State Ext := spike 6541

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
  by_cases h : j.1.val = 6541
  · exact ⟨1, by show Ext.fin (if j.1.val = 6541 then 1 else 0) = _; rw [if_pos h], by norm_num [standardBound]⟩
  · exact ⟨0, by show Ext.fin (if j.1.val = 6541 then 1 else 0) = _; rw [if_neg h], by norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  change TileIndex [131072] at j
  change (spike 6541).mem "q" (TileShape.linearIndex [131072] j) =
    Cell.mk .bf16 (Ext.fin (if j.1.val = 6541 then 1 else 0))
  simp only [spike, TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]

def left : State Ext := (RotaryAngle.Generic.execution back .reference 1024 64 start).val
def right : State Ext := (RotaryAngle.Generic.execution back .halfAngle 1024 64 start).val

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
  rw [candidate_source]; exact (RotaryAngle.Generic.execution back .halfAngle 1024 64 start).property

/-! ### The two angles -/

/-- The frequency of channel 13, `10000^(-13/64)`, to nine digits. -/
theorem freq : In (10582294507 / 68719476736) (5291147255 / 34359738368) (core 13) :=
  core_in 13 (by norm_num) (rep 53 (by norm_num) (10582294507) (-36) (by norm_num) (10582294507 / 68719476736) (by norm_num))
    (rep 53 (by norm_num) (5291147255) (-35) (by norm_num) (5291147255 / 34359738368) (by norm_num))
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)

theorem phase_left : ∃ θ : ℝ, RotaryAngle.Generic.phase back .reference 64 51 13 = Ext.fin θ ∧
    (539697019857 / 68719476736) ≤ θ ∧ θ ≤ (269848510005 / 34359738368) := by
  obtain ⟨f, hf, l, u⟩ := freq
  have e : RotaryAngle.Generic.frequency back .reference 13 = core 13 := rfl
  have p : (((51 % 64 : ℕ) : ℝ)) = 51 := by norm_num [direction]
  refine ⟨51 * f, ?_, by linarith, by linarith⟩
  simp only [RotaryAngle.Generic.phase, e, hf, nat32, back_widen, back_mul, p]

theorem angle_round {f : ℝ} (l : (10582294507 / 68719476736) ≤ f) (u : f ≤ (5291147255 / 34359738368)) :
    nearestIn f11 (51 * f) = Ext.fin (2011 / 256) := by
  have ea : roundP 11 (539697019857 / 68719476736) = (2011 / 256) := (by
      have h := roundP_eval 11 (539697019857 / 68719476736) (2) (-8) (by norm_num) (by norm_num) (by norm_num) (2011)
        (rne_unique _ _ (Or.inl (by rw [abs_lt]; constructor <;> norm_num)))
      rw [h]; norm_num)
  have eb : roundP 11 (269848510005 / 34359738368) = (2011 / 256) := (by
      have h := roundP_eval 11 (269848510005 / 34359738368) (2) (-8) (by norm_num) (by norm_num) (by norm_num) (2011)
        (rne_unique _ _ (Or.inl (by rw [abs_lt]; constructor <;> norm_num)))
      rw [h]; norm_num)
  rw [nearestIn_mid' f11 _ (by rw [abs_of_pos (by linarith)]; norm_num; linarith)
    (by rw [abs_of_pos (by linarith)]; norm_num; linarith) (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin]),
    round_const (by norm_num) ea eb (by linarith) (by linarith)]

theorem phase_right : RotaryAngle.Generic.phase back .halfAngle 64 51 13 = Ext.fin (2011 / 256) := by
  obtain ⟨f, hf, l, u⟩ := freq
  have e : RotaryAngle.Generic.frequency back .halfAngle 13 = core 13 := rfl
  have p : (((51 % 64 : ℕ) : ℝ)) = 51 := by norm_num
  simp only [RotaryAngle.Generic.phase, e, hf, nat32, back_widen, back_mul, p, back_half, angle_round l u]

/-! ### The two stored values -/

theorem span_left : Span (1 / 4096) (1 / 2048) :=
  ⟨(rep 8 (by norm_num) (1) (-12) (by norm_num) (1 / 4096) (by norm_num)), (rep 8 (by norm_num) (1) (-11) (by norm_num) (1 / 2048) (by norm_num)),
    (rep 24 (by norm_num) (1) (-12) (by norm_num) (1 / 4096) (by norm_num)), (rep 24 (by norm_num) (1) (-11) (by norm_num) (1 / 2048) (by norm_num)),
    Or.inl ⟨by norm_num, by norm_num, by norm_num⟩⟩

theorem span_right : Span (-1 / 512) (-1 / 1024) :=
  ⟨(rep 8 (by norm_num) (-1) (-9) (by norm_num) (-1 / 512) (by norm_num)), (rep 8 (by norm_num) (-1) (-10) (by norm_num) (-1 / 1024) (by norm_num)),
    (rep 24 (by norm_num) (-1) (-9) (by norm_num) (-1 / 512) (by norm_num)), (rep 24 (by norm_num) (-1) (-10) (by norm_num) (-1 / 1024) (by norm_num)),
    Or.inr ⟨by norm_num, by norm_num, by norm_num⟩⟩

theorem left_value : In (1 / 4096) (1 / 2048) (RotaryAngle.Generic.scalarResult back .reference 64 start 51 13) := by
  obtain ⟨θ, hθ, l, u⟩ := phase_left
  have c := cos_before θ 1 (1773579 / 5000000000) (3572181 / 10000000000) (by norm_num) (by norm_num)
    (by have g := Real.pi_gt_d6; have l := Real.pi_lt_d6; push_cast; norm_num at g l ⊢; linarith)
    (by have g := Real.pi_gt_d6; have l := Real.pi_lt_d6; push_cast; norm_num at g l ⊢; linarith)
  exact angle_cell _ 64 _ 51 13 (by norm_num) θ hθ (input_hit 6541 51 13 (by norm_num))
    (input_miss 6541 51 (13 + 64) (by norm_num)) span_left (le_trans (by norm_num) c.1) (c.2.trans (by norm_num))

theorem right_value : In (-1 / 512) (-1 / 1024) (RotaryAngle.Generic.scalarResult back .halfAngle 64 start 51 13) := by
  have c := cos_after (2011 / 256) 1 (1189 / 800000) (1191 / 800000) (by norm_num) (by norm_num)
    (by have g := Real.pi_gt_d6; have l := Real.pi_lt_d6; push_cast; norm_num at g l ⊢; linarith)
    (by have g := Real.pi_gt_d6; have l := Real.pi_lt_d6; push_cast; norm_num at g l ⊢; linarith)
  exact angle_cell _ 64 _ 51 13 (by norm_num) _ phase_right (input_hit 6541 51 13 (by norm_num))
    (input_miss 6541 51 (13 + 64) (by norm_num)) span_right (le_trans (by norm_num) c.1) (c.2.trans (by norm_num))

/-! ### Assembly -/

def spot : TileIndex [131072] := (⟨6541, by decide⟩, PUnit.unit)

theorem left_cell : left.mem "out" 6541 =
    Cell.mk .bf16 (RotaryAngle.Generic.scalarResult back .reference 64 start 51 13) := by
  unfold left
  exact angle_out .reference 1024 64 start ⟨51, by decide⟩ ⟨13, by decide⟩ 6541 (by decide)

theorem right_cell : right.mem "out" 6541 =
    Cell.mk .bf16 (RotaryAngle.Generic.scalarResult back .halfAngle 64 start 51 13) := by
  unfold right
  exact angle_out .halfAngle 1024 64 start ⟨51, by decide⟩ ⟨13, by decide⟩ 6541 (by decide)

theorem observed_ne (a b : State Ext) (x y : Ext)
    (hl : a.mem "out" 6541 = Cell.mk .bf16 x) (hr : b.mem "out" 6541 = Cell.mk .bf16 y)
    (hx : In (1 / 4096) (1 / 2048) x) (hy : In (-1 / 512) (-1 / 1024) y) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 6541) ≠ mapCell id (b.mem "out" 6541)
  rw [hl, hr]
  exact cells_ne hx hy (Or.inr (by norm_num))

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, spot, trivial, observed_ne left right _ _ left_cell right_cell left_value right_value⟩

end
end VeriTile.Bench.BugDetection.rope_fp16_angles.Rounded
