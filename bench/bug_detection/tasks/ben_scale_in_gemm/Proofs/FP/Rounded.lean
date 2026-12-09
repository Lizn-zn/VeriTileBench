import bench.bug_detection.tasks.ben_scale_in_gemm.Proofs.FP.ExtReadLane
import bench.bug_detection.tasks.ben_scale_in_gemm.Proofs.FP.ExtSafety
import bench.bug_detection.tasks.ben_scale_in_gemm.FPEquiv
import bench.support.FP.Lemmas.QKNormDimension.ExtAttentionValues
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtFullSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericFrames
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtGraph
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtReadLane
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtSafety
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
import bench.support.FP.Lemmas.QKNormDimension.ExtFormula
import bench.support.FP.Lemmas.QKNormDimension.ExtModel
import bench.support.FP.Lemmas.QKNormDimension.ExtNormValues
import bench.support.FP.Lemmas.QKNormDimension.ExtSource
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.ExtGenericLoop
import bench.support.FP.Lemmas.MaskFill.ExtGenericReadback
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.RMSDivision.ExtExecution
import bench.support.FP.Lemmas.RMSDivision.Rounded
import bench.support.FP.Lemmas.RMSDivision.Source
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.RMSNorm.Model

/-! `ben_scale_in_gemm` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. In head 0, query row 1 is `1` in lane 0; keys 0 and 1 are `254` and
`255` in lane 0; the value at position 0 is `1`; everything else is zero.

Row 1 sees keys 0 and 1, and the output in row 1, lane 0 is the bf16
probability of key 0.

* The original scores the keys `254·c` and `255·c` with `c = 128^(-1/2)`.
  The weight of key 0 is `exp(-c)`, below `31/32`, so its probability is at
  most `31/63` and is stored as at most `63/128`.
* The candidate first scales the query by the bf16 scale `181/2048`. Both
  scores then round to the same bf16 value `45/2`, so the two keys get
  probability exactly `1/2`, which is stored. -/
namespace VeriTile.Bench.BugDetection.ben_scale_in_gemm.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph (OnExt.scale OnExt.qValues OnExt.kValues
  OnExt.vValues OnExt.scores OnExt.probabilities OnExt.resultValues OnExt.dotValues)
open VeriTile.Triton.FP.ScaleInGemm.Rounded (model dotOracle dot_support execution read_lane source_safe
  resultValues candidateProbabilities candidateExp candidateScores scaledQuery observationRow firstLane)
open VeriTile.Triton.FP.ScaleInGemm (source)
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (c c_lo c_hi c_pos sigma back_cast16s
  back_exp_fin rep)
open VeriTile.Triton.FP.QKNormDimension.Rounded (dot_head max_second sum_first_two half8r one8r)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

abbrev Lc : ℝ := 1.4426950408889634

theorem back_mul16s (a b : ℝ) :
    back.binary (some .fp32) .bf16 .mul (.fin a) (.fin b) = nearestIn f8 (a * b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.mul]

/-! ### The witness memory -/

def qWord (a : Nat) : ℝ := if a = 128 then 1 else 0
def kWord (a : Nat) : ℝ := if a = 0 then 254 else if a = 128 then 255 else 0
def vWord (a : Nat) : ℝ := if a = 0 then 1 else 0

def start : State Ext where
  mem := fun q a =>
    if q = "q" then Cell.mk .bf16 (Ext.fin (qWord a))
    else if q = "k" then Cell.mk .bf16 (Ext.fin (kWord a))
    else if q = "v" then Cell.mk .bf16 (Ext.fin (vWord a))
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

abbrev row1 : Fin 16 := ⟨1, by decide⟩
abbrev lane0 : Fin 128 := ⟨0, by decide⟩

/-- Key `j` in lane 0. -/
def kf (j : Fin 16) : ℝ := if j.val = 0 then 254 else if j.val = 1 then 255 else 0

theorem query_row (l : Fin 128) :
    OnExt.qValues start.mem 16 128 0 (row1, l, PUnit.unit) = Ext.fin (if l.val = 0 then 1 else 0) := by
  show Cell.read .bf16 (start.mem "q" ((0*16+1)*128+l.val)) = _
  have e : ((0*16+1)*128+l.val = 128) ↔ l.val = 0 := by omega
  simp [start, Cell.read, qWord, e]

theorem key_col (l : Fin 128) (j : Fin 16) :
    OnExt.kValues start.mem 16 128 0 (l, j, PUnit.unit) = Ext.fin (if l.val = 0 then kf j else 0) := by
  show Cell.read .bf16 (start.mem "k" ((0*16+j.val)*128+l.val)) = _
  have e0 : ((0*16+j.val)*128+l.val = 0) ↔ (l.val = 0 ∧ j.val = 0) := by omega
  have e1 : ((0*16+j.val)*128+l.val = 128) ↔ (l.val = 0 ∧ j.val = 1) := by omega
  simp only [start, Cell.read, kWord, kf, e0, e1]
  by_cases hl : l.val = 0 <;> by_cases h0 : j.val = 0 <;> by_cases h1 : j.val = 1 <;> simp_all

theorem value_col (j : Fin 16) :
    OnExt.vValues start.mem 16 128 0 (j, lane0, PUnit.unit) = Ext.fin (if j.val = 0 then 1 else 0) := by
  show Cell.read .bf16 (start.mem "v" ((0*16+j.val)*128+0)) = _
  have e : ((0*16+j.val)*128+0 = 0) ↔ j.val = 0 := by omega
  simp [start, Cell.read, vWord, e]

theorem scale_c : OnExt.scale (model back) (dotOracle back) (dot_support back) = Ext.fin c := by
  simp only [OnExt.scale, model, back_literal, back_pow _ _ (show (0:ℝ) < 128 by norm_num), back_widen]
  rfl

/-! ### The original -/

theorem key_rep24 (j : Fin 16) : nearestIn f24 (kf j) = Ext.fin (kf j) := by
  unfold kf; split_ifs
  · exact near24 127 1 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · exact near24 255 0 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · exact nearestIn_zero _

theorem key_rep8 (j : Fin 16) : nearestIn f8 (kf j) = Ext.fin (kf j) := by
  unfold kf; split_ifs
  · exact near8 127 1 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · exact near8 255 0 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · exact nearestIn_zero _

theorem product (j : Fin 16) :
    dot (OnExt.qValues start.mem 16 128 0) (OnExt.kValues start.mem 16 128 0) (row1, j, PUnit.unit) =
      Ext.fin (kf j) := by
  have h := dot_first (k := 127) (OnExt.qValues start.mem 16 128 0) (OnExt.kValues start.mem 16 128 0)
    row1 j (fun l => if l.val = 0 then 1 else 0) (fun l => if l.val = 0 then kf j else 0)
    query_row (fun l => key_col l j) (by simpa using key_rep24 j)
    (by intro t; simp [Fin.val_succ])
  simpa using h

def scoreO (j : Fin 16) : Ext :=
  if j.val = 0 then Ext.fin (254 * c) else if j.val = 1 then Ext.fin (255 * c) else Ext.negInf

theorem score_original (j : Fin 16) :
    OnExt.scores (model back) (dotOracle back) (dot_support back) Bool.false start.mem 16 128 0
      (row1, j, PUnit.unit) = scoreO j := by
  show back.cast (some .fp32) .real .real (back.binary (some .fp32) .real .add
    (back.binary (some .fp32) .real .mul
      (back.cast (some .fp32) .bf16 .real (back.cast none .fp32 .bf16
        (dot (OnExt.qValues start.mem 16 128 0) (OnExt.kValues start.mem 16 128 0) (row1, j, PUnit.unit))))
      (OnExt.scale (model back) (dotOracle back) (dot_support back)))
    (if 1 < j.val then back.negInf else back.literal (some .fp32) .real 0)) = _
  rw [product, scale_c, back_cast16, key_rep8, back_widen, back_mul]
  by_cases h0 : j.val = 0
  · have hk : kf j = 254 := by simp [kf, h0]
    rw [hk, if_neg (show ¬ (1 < j.val) by omega), back_literal, back_add, back_widen]
    simp [scoreO, h0]
  · by_cases h1 : j.val = 1
    · have hk : kf j = 255 := by simp [kf, h0, h1]
      rw [hk, if_neg (show ¬ (1 < j.val) by omega), back_literal, back_add, back_widen]
      simp [scoreO, h1]
    · have hk : kf j = 0 := by simp [kf, h0, h1]
      rw [hk, if_pos (show 1 < j.val by omega), back_negInf, back_add_negInf, back_cast_negInf]
      simp [scoreO, h0, h1]

theorem max_original :
    back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true
      (OnExt.scores (model back) (dotOracle back) (dot_support back) Bool.false start.mem 16 128 0)
      (row1, 0, PUnit.unit) = Ext.fin (255 * c) := by
  have pos := c_pos
  apply max_second (n := 14) _ _ _
  · intro k
    show OnExt.scores _ _ _ _ _ _ _ _ (row1,k,PUnit.unit) = _ ∨ ∃ z ≤ 255 * c, OnExt.scores _ _ _ _ _ _ _ _ (row1,k,PUnit.unit) = _
    rw [score_original]
    unfold scoreO
    split_ifs
    · right; exact ⟨254 * c, by linarith, rfl⟩
    · right; exact ⟨255 * c, le_refl _, rfl⟩
    · left; rfl
  · show OnExt.scores _ _ _ _ _ _ _ _ (row1,Fin.succ (0 : Fin 15),PUnit.unit) = _
    rw [score_original]
    rfl

def weightO : Ext := nearestIn f24 ((2 : ℝ) ^ ((254 * c + -(255 * c)) * Lc))

theorem weight_bounds : ∃ E, weightO = Ext.fin E ∧ 1 / 2 ≤ E ∧ E ≤ 31 / 32 := by
  have lo := c_lo
  have hi := c_hi
  have e : (254 * c + -(255 * c)) * Lc = -(c * Lc) := by ring
  have up : (2 : ℝ) ^ ((254 * c + -(255 * c)) * Lc) ≤ 31 / 32 := by
    rw [e]
    have mono : (2 : ℝ) ^ (-(c * Lc)) ≤ (2 : ℝ) ^ (-(1 / 8) : ℝ) :=
      Real.rpow_le_rpow_of_exponent_le (by norm_num) (by unfold Lc; nlinarith)
    have p8 : ((2 : ℝ) ^ (-(1 / 8) : ℝ)) ^ (8 : ℕ) = 1 / 2 := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]
      norm_num [Real.rpow_neg_one]
    have pos : 0 < (2 : ℝ) ^ (-(1 / 8) : ℝ) := Real.rpow_pos_of_pos (by norm_num) _
    have : (2 : ℝ) ^ (-(1 / 8) : ℝ) ≤ 31 / 32 := by
      by_contra h
      push Not at h
      have big := pow_lt_pow_left₀ h (by norm_num) (by norm_num : (8 : ℕ) ≠ 0)
      rw [p8] at big
      norm_num at big
    linarith
  have down : 1 / 2 ≤ (2 : ℝ) ^ ((254 * c + -(255 * c)) * Lc) := by
    rw [e]
    have mono : (2 : ℝ) ^ (-1 : ℝ) ≤ (2 : ℝ) ^ (-(c * Lc)) :=
      Real.rpow_le_rpow_of_exponent_le (by norm_num) (by unfold Lc; nlinarith)
    rw [Real.rpow_neg_one] at mono
    linarith
  obtain ⟨E, hE, h1, h2⟩ := near_in f24 (by norm_num) (by norm_num) (by norm_num [Format.jmin])
    (lo := 1 / 2) (hi := 31 / 32)
    (rep 24 (by norm_num) 1 (-1) (by norm_num) _ (by norm_num))
    (rep 24 (by norm_num) 31 (-5) (by norm_num) _ (by norm_num))
    (by norm_num) (by norm_num) down up
  exact ⟨E, hE, h1, h2⟩

def expO : Values Ext .real [16,16] := fun i =>
  back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
    (OnExt.scores (model back) (dotOracle back) (dot_support back) Bool.false start.mem 16 128 0 i)
    (back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true
      (OnExt.scores (model back) (dotOracle back) (dot_support back) Bool.false start.mem 16 128 0)
      (i.1, (0 : Fin 1), PUnit.unit)))

theorem probability_original (E : ℝ) (hE : weightO = Ext.fin E) (pos : 0 < E + 1) (j : Fin 16) :
    OnExt.probabilities (model back) (dotOracle back) (dot_support back) Bool.false start.mem 16 128 0
      (row1, j, PUnit.unit) =
      nearestIn f8 ((if j.val = 0 then E else if j.val = 1 then 1 else 0) / (E + 1)) := by
  have ex : ∀ k : Fin 16, expO (row1,k,PUnit.unit) = Ext.fin (if k.val = 0 then E else if k.val = 1 then 1 else 0) := by
    intro k
    show back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (OnExt.scores (model back) (dotOracle back) (dot_support back) Bool.false start.mem 16 128 0 (row1,k,PUnit.unit))
      (back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true
        (OnExt.scores (model back) (dotOracle back) (dot_support back) Bool.false start.mem 16 128 0)
        (row1, 0, PUnit.unit))) = _
    rw [max_original, score_original]
    unfold scoreO
    by_cases h0 : k.val = 0
    · rw [if_pos h0, if_pos h0, back_sub, back_exp_fin]; exact hE
    · by_cases h1 : k.val = 1
      · rw [if_neg h0, if_pos h1, if_neg h0, if_pos h1, back_sub, add_neg_cancel, back_exp_zero]
      · rw [if_neg h0, if_neg h1, if_neg h0, if_neg h1, back_sub_negInf, back_exp_negInf]
  have sum : back.reduceSum (some .fp32) (shape := [16,16]) 1 Bool.true expO
      (row1, 0, PUnit.unit) = Ext.fin (E + 1) := by
    rw [sum_row _ _ (fun k : Fin 16 => if k.val = 0 then E else if k.val = 1 then 1 else 0) (fun k => ex k),
      sum_first_two]
  show back.cast none .real .bf16 (back.binary (some .fp32) .real .div (expO (row1, j, PUnit.unit))
    (back.reduceSum (some .fp32) (shape := [16,16]) 1 Bool.true expO (row1, 0, PUnit.unit))) = _
  rw [sum, ex, back_div _ _ pos.ne', back_store]

theorem half_rep24 : roundP 24 (63 / 128 : ℝ) = 63 / 128 := rep 24 (by norm_num) 63 (-7) (by norm_num) _ (by norm_num)
theorem half_rep8 : roundP 8 (63 / 128 : ℝ) = 63 / 128 := rep 8 (by norm_num) 63 (-7) (by norm_num) _ (by norm_num)
theorem quarter24 : roundP 24 (1 / 4 : ℝ) = 1 / 4 := rep 24 (by norm_num) 1 (-2) (by norm_num) _ (by norm_num)
theorem quarter8 : roundP 8 (1 / 4 : ℝ) = 1 / 4 := rep 8 (by norm_num) 1 (-2) (by norm_num) _ (by norm_num)

/-- The original stores a value of at most `63/128`. -/
theorem original_output :
    ∃ z, resultValues back Bool.false start.mem 16 128 0 (row1, lane0, PUnit.unit) = Ext.fin z ∧ z ≤ 63 / 128 := by
  obtain ⟨E, hE, e1, e2⟩ := weight_bounds
  have pos : 0 < E + 1 := by linarith
  have prob := probability_original E hE pos
  obtain ⟨y0, hy0, a0, b0⟩ := near_in f8 (by norm_num) (by norm_num) (by norm_num [Format.jmin])
    quarter8 half_rep8 (by norm_num) (by norm_num) (x := E / (E + 1))
    (by rw [le_div_iff₀ pos]; linarith) (by rw [div_le_iff₀ pos]; linarith)
  obtain ⟨y1, hy1, -, -⟩ := near_in f8 (by norm_num) (by norm_num) (by norm_num [Format.jmin])
    half8r one8r (by norm_num) (by norm_num) (x := 1 / (E + 1))
    (by rw [le_div_iff₀ pos]; linarith) (by rw [div_le_one pos]; linarith)
  have y0pos : 0 < y0 := by linarith
  have m0 : 1 / 4 ≤ roundP 24 y0 := by
    have := roundP_mono (p := 24) (by norm_num) a0; rwa [quarter24] at this
  have m1 : roundP 24 y0 ≤ 63 / 128 := by
    have := roundP_mono (p := 24) (by norm_num) b0; rwa [half_rep24] at this
  have tiny : (2 : ℝ) ^ (-100 : ℤ) ≤ 1 / 4 := by norm_num
  have huge : (63 / 128 : ℝ) ≤ (2 : ℝ) ^ (100 : ℤ) := by norm_num
  have s0 : nearestIn f24 (y0 * 1) = Ext.fin (roundP 24 y0) := by
    rw [mul_one]
    exact nearestIn_mid f24 y0 (by rw [abs_of_pos y0pos]; norm_num <;> linarith) (by rw [abs_of_pos y0pos]; norm_num <;> linarith)
      (by norm_num) (by norm_num [Format.jmin])
  have srep : nearestIn f24 (roundP 24 y0) = Ext.fin (roundP 24 y0) := by
    have spos : 0 < roundP 24 y0 := by linarith
    rw [nearestIn_mid f24 _ (by rw [abs_of_pos spos]; norm_num <;> linarith) (by rw [abs_of_pos spos]; norm_num <;> linarith)
      (by norm_num) (by norm_num [Format.jmin])]
    exact congrArg Ext.fin (roundP_idem (by norm_num) y0)
  have entries : ∀ k : Fin 16, OnExt.probabilities (model back) (dotOracle back) (dot_support back) Bool.false
      start.mem 16 128 0 (row1,k,PUnit.unit) =
      Ext.fin (if k.val = 0 then y0 else if k.val = 1 then y1 else 0) := by
    intro k
    rw [prob]
    by_cases h0 : k.val = 0
    · rw [if_pos h0, if_pos h0, hy0]
    · by_cases h1 : k.val = 1
      · rw [if_neg h0, if_pos h1, if_neg h0, if_pos h1, hy1]
      · rw [if_neg h0, if_neg h1, if_neg h0, if_neg h1, zero_div, nearestIn_zero]
  have d := dot_head (k := 15) _ _ row1 lane0 (fun k : Fin 16 => if k.val = 0 then y0 else if k.val = 1 then y1 else 0)
    (fun k : Fin 16 => if k.val = 0 then 1 else 0) entries value_col (roundP 24 y0)
    (by simpa using s0) srep (by intro t; simp)
  obtain ⟨z, hz, -, z1⟩ := near_in f8 (by norm_num) (by norm_num) (by norm_num [Format.jmin])
    quarter8 half_rep8 (by norm_num) (by norm_num) m0 m1
  refine ⟨z, ?_, z1⟩
  show back.cast none .fp32 .bf16 (dot (OnExt.probabilities (model back) (dotOracle back) (dot_support back) Bool.false
    start.mem 16 128 0) (OnExt.vValues start.mem 16 128 0) (row1, lane0, PUnit.unit)) = _
  rw [d, back_cast16, hz]

/-! ### The candidate -/

theorem scaled_row (l : Fin 128) :
    scaledQuery back start.mem 16 128 0 (row1, l, PUnit.unit) = Ext.fin (if l.val = 0 then 181 / 2048 else 0) := by
  show back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .mul
    (OnExt.qValues start.mem 16 128 0 (row1, l, PUnit.unit))
    (back.cast (some .fp32) .real .bf16 (OnExt.scale (model back) (dotOracle back) (dot_support back)))) = _
  have r : nearestIn f8 (181 / 2048) = Ext.fin (181 / 2048) :=
    near8 181 (-11) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  rw [query_row, scale_c, back_cast16s, sigma, back_mul16s]
  split_ifs
  · rw [one_mul, r, back_cast16, r]
  · rw [zero_mul, nearestIn_zero, back_cast16, nearestIn_zero]

def kc (j : Fin 16) : ℝ := 181 / 2048 * kf j

theorem kc_rep (j : Fin 16) : nearestIn f24 (kc j) = Ext.fin (kc j) := by
  unfold kc kf; split_ifs
  · exact near24 45974 (-11) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · exact near24 46155 (-11) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · rw [mul_zero]; exact nearestIn_zero _

theorem kc_round (j : Fin 16) (h : j.val ≤ 1) : nearestIn f8 (kc j) = Ext.fin (45 / 2) := by
  have hb : ∀ x : ℝ, 22.4375 < x → x < 22.5625 → nearestIn f8 x = Ext.fin (45 / 2) := by
    intro x lo hi
    rw [VeriTile.Bench.Lemmas.RMSDivision.Rounded.round_at f8 (by norm_num)
      (by norm_num [Format.jmin]) 4 (by norm_num) (by norm_num) 180 x
      (by norm_num; linarith) (by norm_num; linarith) (by norm_num; linarith) (by norm_num; linarith)]
    norm_num
  unfold kc kf
  by_cases h0 : j.val = 0
  · rw [if_pos h0]; exact hb _ (by norm_num) (by norm_num)
  · rw [if_neg h0, if_pos (by omega)]; exact hb _ (by norm_num) (by norm_num)

theorem candidate_product (j : Fin 16) :
    dot (scaledQuery back start.mem 16 128 0) (OnExt.kValues start.mem 16 128 0) (row1, j, PUnit.unit) =
      Ext.fin (kc j) := by
  have h := dot_first (k := 127) (scaledQuery back start.mem 16 128 0) (OnExt.kValues start.mem 16 128 0)
    row1 j (fun l => if l.val = 0 then 181 / 2048 else 0) (fun l => if l.val = 0 then kf j else 0)
    scaled_row (fun l => key_col l j) (by simpa [kc] using kc_rep j)
    (by intro t; simp [Fin.val_succ])
  simpa [kc] using h

def scoreC (j : Fin 16) : Ext := if j.val ≤ 1 then Ext.fin (45 / 2) else Ext.negInf

theorem score_candidate (j : Fin 16) :
    candidateScores back start.mem 16 128 0 (row1, j, PUnit.unit) = scoreC j := by
  show back.cast (some .fp32) .real .real (back.binary (some .fp32) .real .add
    (back.cast (some .fp32) .bf16 .real (back.cast none .fp32 .bf16
      (dot (scaledQuery back start.mem 16 128 0) (OnExt.kValues start.mem 16 128 0) (row1, j, PUnit.unit))))
    (if row1 < j then back.negInf else back.literal (some .fp32) .real 0.0)) = _
  rw [candidate_product, back_cast16]
  unfold scoreC
  by_cases h : j.val ≤ 1
  · rw [kc_round j h, back_widen, if_neg (by rw [Fin.lt_def]; simp; omega), back_literal, back_add, back_widen,
      if_pos h]; norm_num
  · have z : kc j = 0 := by unfold kc kf; rw [if_neg (by omega), if_neg (by omega), mul_zero]
    rw [z, nearestIn_zero, back_widen, if_pos (by rw [Fin.lt_def]; simp; omega), back_negInf, back_add_negInf,
      back_cast_negInf, if_neg h]

theorem max_candidate :
    back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true (candidateScores back start.mem 16 128 0)
      (row1, 0, PUnit.unit) = Ext.fin (45 / 2) := by
  apply max_second (n := 14) _ _ _
  · intro k
    show candidateScores back start.mem 16 128 0 (row1,k,PUnit.unit) = _ ∨
      ∃ z ≤ 45 / 2, candidateScores back start.mem 16 128 0 (row1,k,PUnit.unit) = _
    rw [score_candidate]
    unfold scoreC
    split_ifs
    · right; exact ⟨45 / 2, le_refl _, rfl⟩
    · left; rfl
  · show candidateScores back start.mem 16 128 0 (row1,Fin.succ (0 : Fin 15),PUnit.unit) = _
    rw [score_candidate]
    rfl

theorem exp_candidate (k : Fin 16) :
    candidateExp back start.mem 16 128 0 (row1, k, PUnit.unit) = Ext.fin (if k.val ≤ 1 then 1 else 0) := by
  show back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
    (candidateScores back start.mem 16 128 0 (row1, k, PUnit.unit))
    (back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true (candidateScores back start.mem 16 128 0)
      (row1, 0, PUnit.unit))) = _
  rw [max_candidate, score_candidate]
  unfold scoreC
  by_cases h : k.val ≤ 1
  · rw [if_pos h, if_pos h, back_sub, add_neg_cancel, back_exp_zero]
  · rw [if_neg h, if_neg h, back_sub_negInf, back_exp_negInf]

theorem sum_two : (∑ k : Fin 16, if k.val ≤ 1 then (1 : ℝ) else 0) = 2 := by
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ]
  simp [Fin.succ]
  norm_num

theorem probability_candidate (k : Fin 16) :
    candidateProbabilities back start.mem 16 128 0 (row1, k, PUnit.unit) =
      Ext.fin (if k.val ≤ 1 then 1 / 2 else 0) := by
  have sum : back.reduceSum (some .fp32) (shape := [16,16]) 1 Bool.true (candidateExp back start.mem 16 128 0)
      (row1, 0, PUnit.unit) = Ext.fin 2 := by
    rw [sum_row _ _ (fun k : Fin 16 => if k.val ≤ 1 then 1 else 0) (fun k => exp_candidate k), sum_two]
  show back.cast none .real .bf16 (back.binary (some .fp32) .real .div
    (candidateExp back start.mem 16 128 0 (row1, k, PUnit.unit))
    (back.reduceSum (some .fp32) (shape := [16,16]) 1 Bool.true (candidateExp back start.mem 16 128 0)
      (row1, 0, PUnit.unit))) = _
  rw [sum, exp_candidate, back_div _ _ (by norm_num), back_store]
  split_ifs
  · exact near8 1 (-1) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · rw [zero_div]; exact nearestIn_zero _

/-- The candidate stores `1/2`. -/
theorem candidate_output :
    resultValues back Bool.true start.mem 16 128 0 (row1, lane0, PUnit.unit) = Ext.fin (1 / 2) := by
  show back.cast none .fp32 .bf16 (dot (candidateProbabilities back start.mem 16 128 0)
    (OnExt.vValues start.mem 16 128 0) (row1, lane0, PUnit.unit)) = _
  have h := dot_first (k := 15) (candidateProbabilities back start.mem 16 128 0) (OnExt.vValues start.mem 16 128 0)
    row1 lane0 (fun k => if k.val ≤ 1 then 1 / 2 else 0) (fun k => if k.val = 0 then 1 else 0)
    probability_candidate value_col
    (by simpa using near24 1 (-1) (by norm_num) (by norm_num) (by norm_num) (1 / 2) (by norm_num))
    (by intro t; simp [Fin.val_succ])
  rw [h, back_cast16]
  simpa using near8 1 (-1) (by norm_num) (by norm_num) (by norm_num) (1 / 2) (by norm_num)

/-! ### Assembly -/

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i)))
  · exact fun j => Ext.fin (qWord j.1.val)
  · exact fun j => Ext.fin (kWord j.1.val)
  · exact fun j => Ext.fin (vWord j.1.val)

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 32768 else 0

theorem bound (q : RegionName) (h : q ∈ (IO.FP.io Ext).buffers) : bounds q = 32768 := by
  simp [bounds, h]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [16*16*128] at j
      change TileShape.linearIndex [16*16*128] j < bounds "q"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "q" (by simp [IO.FP.io, IO.core])] using j.1.isLt
    · change TileIndex [16*16*128] at j
      change TileShape.linearIndex [16*16*128] j < bounds "k"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "k" (by simp [IO.FP.io, IO.core])] using j.1.isLt
    · change TileIndex [16*16*128] at j
      change TileShape.linearIndex [16*16*128] j < bounds "v"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "v" (by simp [IO.FP.io, IO.core])] using j.1.isLt
  · intro o j _
    fin_cases o
    change TileIndex [16*16*128] at j
    change TileShape.linearIndex [16*16*128] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
      bound "out" (by simp [IO.FP.io, IO.core])] using j.1.isLt
  · intro s
    exact Fin.elim0 s

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact ⟨_, rfl, by unfold qWord; split_ifs <;> norm_num [standardBound]⟩
  · exact ⟨_, rfl, by unfold kWord; split_ifs <;> norm_num [standardBound]⟩
  · exact ⟨_, rfl, by unfold vWord; split_ifs <;> norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  · change TileIndex [16*16*128] at j
    change start.mem "q" (TileShape.linearIndex [16*16*128] j) = Cell.mk .bf16 (Ext.fin (qWord j.1.val))
    rw [show TileShape.linearIndex [16*16*128] j = j.1.val by simp [TileShape.linearIndex, TileShape.product]]
    rfl
  · change TileIndex [16*16*128] at j
    change start.mem "k" (TileShape.linearIndex [16*16*128] j) = Cell.mk .bf16 (Ext.fin (kWord j.1.val))
    rw [show TileShape.linearIndex [16*16*128] j = j.1.val by simp [TileShape.linearIndex, TileShape.product]]
    rfl
  · change TileIndex [16*16*128] at j
    change start.mem "v" (TileShape.linearIndex [16*16*128] j) = Cell.mk .bf16 (Ext.fin (vWord j.1.val))
    rw [show TileShape.linearIndex [16*16*128] j = j.1.val by simp [TileShape.linearIndex, TileShape.product]]
    rfl

theorem original_source : Kernels.original = source Bool.false 16 16 128 := by rfl
theorem candidate_source : Kernels.candidate = source Bool.true 16 16 128 := by rfl

theorem cell (candidate : Bool) :
    (execution back candidate 16 16 128 (by decide) start).val.mem "out" 2048 =
      Cell.mk .bf16 (resultValues back candidate start.mem 16 128 0 (row1, lane0, PUnit.unit)) :=
  read_lane back candidate 14 (by decide) start

theorem observed_ne (a b : State Ext) (z : ℝ) (hz : z ≤ 63 / 128)
    (hl : a.mem "out" 2048 = Cell.mk .bf16 (Ext.fin z))
    (hr : b.mem "out" 2048 = Cell.mk .bf16 (Ext.fin (1 / 2))) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨2048, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨2048, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 2048) ≠ mapCell id (b.mem "out" 2048)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  linarith

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨z, hz, bound_z⟩ := original_output
  have hq : 32768 ≤ bounds "q" := by rw [bound "q" (by simp [IO.FP.io, IO.core])]
  have hk : 32768 ≤ bounds "k" := by rw [bound "k" (by simp [IO.FP.io, IO.core])]
  have hv : 32768 ≤ bounds "v" := by rw [bound "v" (by simp [IO.FP.io, IO.core])]
  have ho : 32768 ≤ bounds "out" := by rw [bound "out" (by simp [IO.FP.io, IO.core])]
  refine ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start,
    (execution back Bool.false 16 16 128 (by decide) start).val,
    (execution back Bool.true 16 16 128 (by decide) start).val,
    in_bounds, input_cells, ?_, ?_, ?_, ?_, ⟨0, by decide⟩, (⟨2048, by decide⟩, PUnit.unit), trivial,
    observed_ne _ _ z bound_z (by rw [cell, hz]) (by rw [cell, candidate_output])⟩
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
    rw [original_source]
    exact source_safe back Bool.false bounds hq hk hv ho start
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
    rw [candidate_source]
    exact source_safe back Bool.true bounds hq hk hv ho start
  · rw [runSchedule_singleton]
    show run back Kernels.original.surfaceBody start = some _
    rw [original_source]
    exact (execution back Bool.false 16 16 128 (by decide) start).property
  · rw [runSchedule_singleton]
    show run back Kernels.candidate.surfaceBody start = some _
    rw [candidate_source]
    exact (execution back Bool.true 16 16 128 (by decide) start).property

#axiomsClean inequivalent
end
end VeriTile.Bench.BugDetection.ben_scale_in_gemm.Rounded
