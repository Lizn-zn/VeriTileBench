import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtFullSafety
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtGraph
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtStages
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtReadLane
import bench.bug_detection.tasks.attention_bf16_softmax.IO
import bench.bug_detection.tasks.attention_bf16_softmax.FPEquiv
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
set_option autoImplicit false
/-! `attention_bf16_softmax` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. One query element is `68` and one key element is `1`, so that in row 1
of head 0 the two unmasked scores are `6` and `0`; the value at position 0 is
`1`. The weights before normalisation are `1` and `e ≈ 2^-8.66`. The original
normalises in fp32: the first probability is `1/(1+e) < 1 - 2^-9`, stored as at
most `255/256`. The candidate sums in bf16, where `1 + e` rounds to `1`, so its
first probability is exactly `1`. -/
namespace VeriTile.Bench.BugDetection.attention_bf16_softmax.Rounded
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.BF16AttentionSoftmax (source)
open VeriTile.Triton.FP.BF16AttentionSoftmax.Ported
open VeriTile.Triton.FP.FiniteMaskAttention (OnExt.qValues OnExt.kValues OnExt.vValues OnExt.scale
  OnExt.scores OnExt.maskedScore OnExt.probabilities OnExt.resultValues OnExt.dotValues OnExt.keyHead)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-! ### Scalar rounding facts -/

theorem w_pos : 0 < w := Real.rpow_pos_of_pos (by norm_num) _

/-! ### Backend operations used by the two kernels -/

/-! ### The backend bundle -/

/-! ### The witness -/

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i)))
  · exact fun j => Ext.fin (if j.1.val = 128 then 68 else 0)
  · exact fun j => Ext.fin (if j.1.val = 0 then 1 else 0)
  · exact fun j => Ext.fin (if j.1.val = 0 then 1 else 0)

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 524288 else 0

theorem q_bound : bounds "q" = 524288 := by simp [bounds, IO.FP.io, IO.core]
theorem k_bound : bounds "k" = 524288 := by simp [bounds, IO.FP.io, IO.core]
theorem v_bound : bounds "v" = 524288 := by simp [bounds, IO.FP.io, IO.core]
theorem out_bound : bounds "out" = 524288 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [524288] at j
      change TileShape.linearIndex [524288] j < bounds "q"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,q_bound] using j.1.isLt
    · change TileIndex [262144] at j
      change TileShape.linearIndex [262144] j < bounds "k"
      have h : j.1.val < 524288 := j.1.isLt.trans (by decide)
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,k_bound] using h
    · change TileIndex [262144] at j
      change TileShape.linearIndex [262144] j < bounds "v"
      have h : j.1.val < 524288 := j.1.isLt.trans (by decide)
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,v_bound] using h
  · intro o j _
    fin_cases o
    change TileIndex [524288] at j
    change TileShape.linearIndex [524288] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,out_bound] using j.1.isLt
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · refine ⟨_, rfl, ?_⟩
    split_ifs <;> norm_num [standardBound]
  · refine ⟨_, rfl, ?_⟩
    split_ifs <;> norm_num [standardBound]
  · refine ⟨_, rfl, ?_⟩
    split_ifs <;> norm_num [standardBound]

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  · change TileIndex [524288] at j
    show start.mem "q" (TileShape.linearIndex [524288] j) = Cell.mk .bf16 (Ext.fin (if j.1.val = 128 then 68 else 0))
    simp only [start, if_true, TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]
  · change TileIndex [262144] at j
    show start.mem "k" (TileShape.linearIndex [262144] j) = Cell.mk .bf16 (Ext.fin (if j.1.val = 0 then 1 else 0))
    simp [start, TileShape.linearIndex, TileShape.product]
  · change TileIndex [262144] at j
    show start.mem "v" (TileShape.linearIndex [262144] j) = Cell.mk .bf16 (Ext.fin (if j.1.val = 0 then 1 else 0))
    simp [start, TileShape.linearIndex, TileShape.product]

/-! ### Row 1 of head 0, for any sequence length `n + 2` -/

/-! ### The original stores at most `255/256` -/

/-- Row 1 of the original probabilities. -/
theorem original_probability (n : Nat) :
    ∃ (m : ℤ) (y : ℝ), 0 ≤ m ∧ m ≤ 255 ∧ ∀ t : Fin (n+2),
      OnExt.probabilities back dot dot_ok Bool.false start.mem (n+2) 128 0 (observationRow n,t,PUnit.unit) =
        Ext.fin (if t.val = 0 then (m : ℝ) / 256 else if t.val = 1 then y else 0) := by
  obtain ⟨e, he, e1, e2⟩ := window24 w_lo w_hi
  have epos : (0 : ℝ) < 1 + e := by linarith
  obtain ⟨m, m0, m255, hm⟩ := below_one e1 e2
  obtain ⟨y, hy⟩ := nearestIn_finite f8 (by norm_num) (by norm_num) (e / (1 + e)) (by
    rw [abs_of_nonneg (by positivity)]
    have : e / (1 + e) ≤ 1 := by rw [div_le_one epos]; linarith
    have big : (1 : ℝ) ≤ (2 : ℝ) ^ (127 : ℤ) := one_le_zpow₀ (by norm_num) (by norm_num)
    exact le_trans this big)
  refine ⟨m, y, m0, m255, ?_⟩
  have maximum : back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
      (OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0)
      (observationRow n,(0 : Fin 1),PUnit.unit) = Ext.fin 6 := by
    apply max_row_le (n := n+1)
    · show OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0
        (observationRow n,(0 : Fin (n+2)),PUnit.unit) = _
      rw [original_score]; simp
    · intro k
      refine Or.inr ?_
      show ∃ y ≤ (6 : ℝ), OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0
        (observationRow n,k,PUnit.unit) = Ext.fin y
      rw [original_score]
      refine ⟨_, ?_, rfl⟩
      split_ifs <;> norm_num [mask]
  have weight (k : Fin (n+2)) : back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0 (observationRow n,k,PUnit.unit))
      (Ext.fin 6)) = Ext.fin (if k.val = 0 then 1 else if k.val = 1 then e else 0) := by
    rw [original_score]
    by_cases h0 : k.val = 0
    · rw [if_pos h0, if_pos h0, back_sub, add_neg_cancel, back_exp_zero]
    · by_cases h1 : k.val = 1
      · rw [if_neg h0, if_neg h0, if_pos h1, if_pos h1, back_sub, zero_add, back_exp_fin]
        exact he
      · rw [if_neg h0, if_neg h0, if_neg h1, if_neg h1, back_sub, back_exp_fin]
        exact mask_weight
  have sum : back.reduceSum (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
      (fun i : TileIndex [n+2,n+2] => back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
        (OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0 i)
        (back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
          (OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0) (i.1,(0 : Fin 1),PUnit.unit))))
      (observationRow n,(0 : Fin 1),PUnit.unit) =
        Ext.fin (∑ k : Fin (n+2), if k.val = 0 then 1 else if k.val = 1 then e else 0) := by
    apply sum_row
    intro k
    show back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0 (observationRow n,k,PUnit.unit))
      (back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
        (OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0)
        (observationRow n,(0 : Fin 1),PUnit.unit))) = _
    rw [maximum, weight]
  intro t
  show back.cast none .real .bf16 (back.binary (some .fp32) .real .div
    (back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0 (observationRow n,t,PUnit.unit))
      (back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
        (OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0)
        (observationRow n,(0 : Fin 1),PUnit.unit))))
    (back.reduceSum (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
      (fun i : TileIndex [n+2,n+2] => back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
        (OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0 i)
        (back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
          (OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0) (i.1,(0 : Fin 1),PUnit.unit))))
      (observationRow n,(0 : Fin 1),PUnit.unit))) = _
  rw [sum, maximum, weight, sum_two, back_div _ _ epos.ne', back_store]
  by_cases h0 : t.val = 0
  · rw [if_pos h0, if_pos h0]; exact hm
  · by_cases h1 : t.val = 1
    · rw [if_neg h0, if_neg h0, if_pos h1, if_pos h1]; exact hy
    · rw [if_neg h0, if_neg h0, if_neg h1, if_neg h1, zero_div]; exact nearestIn_zero _

theorem original_result (n : Nat) :
    ∃ m : ℤ, m ≤ 255 ∧ OnExt.resultValues back dot dot_ok Bool.false start.mem (n+2) 128 0
      (observationRow n,firstLane,PUnit.unit) = Ext.fin ((m : ℝ) / 256) := by
  obtain ⟨m, y, m0, m255, row⟩ := original_probability n
  refine ⟨m, m255, ?_⟩
  have mr : (m : ℝ) ≤ 255 := by exact_mod_cast m255
  have mn : (0 : ℝ) ≤ (m : ℝ) := by exact_mod_cast m0
  have keep24 : nearestIn f24 ((m : ℝ) / 256) = Ext.fin ((m : ℝ) / 256) :=
    near24 m (-8) (by rw [abs_of_nonneg m0]; omega) (by norm_num)
      (by rw [abs_of_nonneg (by positivity)]; norm_num; linarith) _ (by norm_num; ring)
  have keep8 : nearestIn f8 ((m : ℝ) / 256) = Ext.fin ((m : ℝ) / 256) :=
    near8 m (-8) (by rw [abs_of_nonneg m0]; omega) (by norm_num)
      (by rw [abs_of_nonneg (by positivity)]; norm_num; linarith) _ (by norm_num; ring)
  have h := dot_first (k := n+1) (OnExt.probabilities back dot dot_ok Bool.false start.mem (n+2) 128 0)
    (OnExt.vValues start.mem (n+2) 128 0) (observationRow n) (0 : Fin 128)
    (fun t => if t.val = 0 then (m : ℝ) / 256 else if t.val = 1 then y else 0)
    (fun t => if t.val = 0 then 1 else 0) row (v_col n)
    (by simp only [Fin.val_zero, ↓reduceIte, mul_one]; exact keep24)
    (by intro u; simp)
  simp only [Fin.val_zero, ↓reduceIte, mul_one] at h
  show back.cast none .fp32 .bf16 (dot (OnExt.probabilities back dot dot_ok Bool.false start.mem (n+2) 128 0)
    (OnExt.vValues start.mem (n+2) 128 0) (observationRow n,(0 : Fin 128),PUnit.unit)) = _
  rw [h, back_cast16, keep8]

/-! ### The candidate stores `1` -/

/-! ### Assembly -/

theorem original_source : Kernels.original = source Bool.false 16 256 128 := by rfl
theorem candidate_source : Kernels.candidate = source Bool.true 16 256 128 := by rfl

theorem cell_original (n : Nat) (pos : 0 < n + 2) :
    ∃ m : ℤ, m ≤ 255 ∧ (execution bundle Bool.false 16 (n+2) 128 pos start).val.mem "out" 2048 =
      Cell.mk .bf16 (Ext.fin ((m : ℝ) / 256)) := by
  obtain ⟨m, hm, value⟩ := original_result n
  have same : resultValues bundle Bool.false start.mem (n+2) 128 0 (observationRow n,firstLane,PUnit.unit) =
      Ext.fin ((m : ℝ) / 256) := value
  exact ⟨m, hm, (read_lane bundle Bool.false n pos start).trans (congrArg (Cell.mk .bf16) same)⟩

theorem left_cell : ∃ m : ℤ, m ≤ 255 ∧ left.mem "out" 2048 = Cell.mk .bf16 (Ext.fin ((m : ℝ) / 256)) := by
  unfold left
  exact cell_original 254 positive

theorem safe_side (flag : Bool) :
    Safety.traceSafeList back bounds (source flag 16 (254+2) 128).surfaceBody start :=
  source_safe bundle flag (254+2) positive bounds (by rw [q_bound]) (by rw [k_bound]; decide)
    (by rw [v_bound]; decide) (by rw [out_bound]) start

theorem safe_left : ScheduleSafe bounds [job Kernels.original N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
  rw [original_source]; exact safe_side _

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
  rw [candidate_source]; exact safe_side _

theorem run_left : runSchedule [job Kernels.original N plans] start = some left := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody start = some left
  rw [original_source]
  exact (execution bundle Bool.false 16 (254+2) 128 positive start).property

theorem run_right : runSchedule [job Kernels.candidate N plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]
  exact (execution bundle Bool.true 16 (254+2) 128 positive start).property

theorem observed_ne (a b : State Ext) (m : ℤ) (hm : m ≤ 255)
    (hl : a.mem "out" 2048 = Cell.mk .bf16 (Ext.fin ((m : ℝ) / 256)))
    (hr : b.mem "out" 2048 = Cell.mk .bf16 (Ext.fin 1)) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 2048) ≠ mapCell id (b.mem "out" 2048)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  have mr : (m : ℝ) ≤ 255 := by exact_mod_cast hm
  rw [div_eq_iff (by norm_num)] at values
  linarith

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨m, hm, cell⟩ := left_cell
  exact ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, spot, trivial, observed_ne left right m hm cell right_cell⟩

end
end VeriTile.Bench.BugDetection.attention_bf16_softmax.Rounded

