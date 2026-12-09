import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import bench.support.FP.DenseTile
import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Single
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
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
import bench.support.FP.Lemmas.QKNormDimension.ExtSource
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.ExtGenericLoop
import bench.support.FP.Lemmas.MaskFill.ExtGenericReadback
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
set_option autoImplicit false
/-! Normalised queries and keys of head 0 on the counterexample memory, in the
backend that keeps fp32 arithmetic exact and rounds everything else to nearest.

Query row 1 of head 0 holds `1024` in lanes 0 and 1; key column 1 of head 0
holds `1024` in lanes 0 and 2; every other query and key element is zero, and
both weight vectors are `2`. The original divides the sum of squares `2^21` by
the head width `128` and normalises those lanes to `1024 · 2^-7 · 2 = 16`. The
candidate divides by all `2048` lanes of the row and normalises them to
`1024 · 2^-5 · 2 = 64`. -/
namespace VeriTile.Triton.FP.QKNormDimension.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (roundP_at)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

structure SampleMemory (mem : RegionName → Nat → Cell Ext) : Prop where
  query : ∀ i, mem "q" i = Cell.mk .bf16 (Ext.fin (if i = 128 ∨ i = 129 then 1024 else 0))
  key : ∀ i, mem "k" i = Cell.mk .bf16 (Ext.fin (if i = 128 ∨ i = 130 then 1024 else 0))
  value : ∀ i, mem "v" i = Cell.mk .bf16 (Ext.fin (if i = 0 then 1 else 0))
  queryWeight : ∀ i, mem "qw" i = Cell.mk .real (Ext.fin 2)
  keyWeight : ∀ i, mem "kw" i = Cell.mk .real (Ext.fin 2)

/-! ### Loaded tiles -/

theorem loaded_query (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (r : Fin 16) (l : Fin 128) :
    loadedQuery rest mem 0 (r,l,PUnit.unit) = Ext.fin (if r.val = 1 ∧ l.val < 2 then 1024 else 0) := by
  have e : ((0*16+r.val)*128+l.val = 128 ∨ (0*16+r.val)*128+l.val = 129) ↔ (r.val = 1 ∧ l.val < 2) := by omega
  show back.cast (some .fp32) .bf16 .real (Cell.read .bf16 (mem "q" ((0*16+r.val)*128+l.val))) = _
  rw [sample.query]
  simp only [Cell.read, e, dite_true, back_widen]

theorem all_queries (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (r : Fin 16) (a : Fin 2048) :
    allQueries rest mem (r,a,PUnit.unit) = Ext.fin (if r.val = 1 ∧ a.val < 2 then 1024 else 0) := by
  have e : (((a.val/128)*16+r.val)*128+a.val%128 = 128 ∨ ((a.val/128)*16+r.val)*128+a.val%128 = 129) ↔
      (r.val = 1 ∧ a.val < 2) := by omega
  show back.cast (some .fp32) .bf16 .real (Cell.read .bf16 (mem "q" (((a.val/128)*16+r.val)*128+a.val%128))) = _
  rw [sample.query]
  simp only [Cell.read, e, dite_true, back_widen]

theorem loaded_key (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (l : Fin 128) (j : Fin 16) :
    loadedKey rest mem 0 (l,j,PUnit.unit) = Ext.fin (if j.val = 1 ∧ (l.val = 0 ∨ l.val = 2) then 1024 else 0) := by
  have e : ((0*16+j.val)*128+l.val = 128 ∨ (0*16+j.val)*128+l.val = 130) ↔ (j.val = 1 ∧ (l.val = 0 ∨ l.val = 2)) := by
    omega
  show back.cast (some .fp32) .bf16 .real (Cell.read .bf16 (mem "k" ((0*16+j.val)*128+l.val))) = _
  rw [sample.key]
  simp only [Cell.read, e, dite_true, back_widen]

theorem all_keys (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem)
    (a : Fin 2048) (j : Fin 16) :
    allKeys rest mem (a,j,PUnit.unit) = Ext.fin (if j.val = 1 ∧ (a.val = 0 ∨ a.val = 2) then 1024 else 0) := by
  have e : (((a.val/128)*16+j.val)*128+a.val%128 = 128 ∨ ((a.val/128)*16+j.val)*128+a.val%128 = 130) ↔
      (j.val = 1 ∧ (a.val = 0 ∨ a.val = 2)) := by omega
  show back.cast (some .fp32) .bf16 .real (Cell.read .bf16 (mem "k" (((a.val/128)*16+j.val)*128+a.val%128))) = _
  rw [sample.key]
  simp only [Cell.read, e, dite_true, back_widen]

theorem weight_two (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (region : RegionName)
    (h : ∀ i, mem region i = Cell.mk .real (Ext.fin 2)) (i : Fin 128) :
    loadedWeight rest region mem i = Ext.fin 2 := by
  show back.fp32Load (Cell.read .real (mem region i.val)) = _
  rw [h]
  simp only [Cell.read, dite_true]
  rw [back_load]
  exact near24 1 1 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

/-! ### Sums of squares -/

theorem sum_two (n : Nat) (hn : 2 ≤ n) (c : ℝ) (P : Prop) [Decidable P] :
    (∑ l : Fin n, if P ∧ l.val < 2 then c else 0) = if P then 2 * c else 0 := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 2 := ⟨n - 2, by omega⟩
  by_cases hP : P
  · rw [Fin.sum_univ_succ, Fin.sum_univ_succ]
    simp [hP, Fin.succ]
    ring
  · simp [hP]

theorem sum_even (n : Nat) (hn : 3 ≤ n) (c : ℝ) (P : Prop) [Decidable P] :
    (∑ l : Fin n, if P ∧ (l.val = 0 ∨ l.val = 2) then c else 0) = if P then 2 * c else 0 := by
  obtain ⟨m, rfl⟩ : ∃ m, n = m + 3 := ⟨n - 3, by omega⟩
  by_cases hP : P
  · rw [Fin.sum_univ_succ, Fin.sum_univ_succ, Fin.sum_univ_succ]
    simp [hP, Fin.succ]
    ring
  · simp [hP]

theorem square_value (rest : Algebra Ext) {shape : TileShape} (values : Values Ext .real shape)
    (i : TileIndex shape) (P : Prop) [Decidable P]
    (h : values i = Ext.fin (if P then 1024 else 0)) :
    square rest values i = Ext.fin (if P then 2^20 else 0) := by
  show back.binary (some .fp32) .real .mul (values i) (values i) = _
  rw [h, back_mul]
  split_ifs <;> norm_num

theorem sum_col {rows width : Nat} (xs : Values Ext .real [rows,width]) (i : TileIndex [1,width])
    (f : Fin rows → ℝ)
    (h : ∀ k, xs (TileShape.replaceAxisIndex [rows,width] 0 i k) = .fin (f k)) :
    back.reduceSum (some .fp32) (shape := [rows,width]) 0 Bool.true xs i = .fin (∑ k, f k) := by
  show FP.ScalarReduction.value (algebraOf N plans) _ _ _ = _
  refine (tree_value (FP.ScalarReduction.inputs [rows,width] 0 Bool.true xs i) f h _).trans ?_
  exact congrArg Ext.fin (Exact.plan_sum f _)

theorem query_total (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (r : Fin 16) :
    queryTotal rest candidate mem 0 r = Ext.fin (if r.val = 1 then 2^21 else 0) := by
  cases candidate
  · show back.reduceSum (some .fp32) (shape:=[16,128]) 1 Bool.true (square rest (loadedQuery rest mem 0))
      (r,0,PUnit.unit) = _
    rw [sum_row _ _ (fun l : Fin 128 => if r.val = 1 ∧ l.val < 2 then 2^20 else 0)
      (fun l => square_value rest _ _ _ (loaded_query rest mem sample r l)), sum_two 128 (by norm_num)]
    norm_num
  · show back.reduceSum (some .fp32) (shape:=[16,2048]) 1 Bool.true (square rest (allQueries rest mem))
      (r,0,PUnit.unit) = _
    rw [sum_row _ _ (fun a : Fin 2048 => if r.val = 1 ∧ a.val < 2 then 2^20 else 0)
      (fun a => square_value rest _ _ _ (all_queries rest mem sample r a)), sum_two 2048 (by norm_num)]
    norm_num

theorem key_total (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (j : Fin 16) :
    keyTotal rest candidate mem 0 j = Ext.fin (if j.val = 1 then 2^21 else 0) := by
  cases candidate
  · show back.reduceSum (some .fp32) (shape:=[128,16]) 0 Bool.true (square rest (loadedKey rest mem 0))
      (0,j,PUnit.unit) = _
    rw [sum_col _ _ (fun l : Fin 128 => if j.val = 1 ∧ (l.val = 0 ∨ l.val = 2) then 2^20 else 0)
      (fun l => square_value rest _ _ _ (loaded_key rest mem sample l j)), sum_even 128 (by norm_num)]
    norm_num
  · show back.reduceSum (some .fp32) (shape:=[2048,16]) 0 Bool.true (square rest (allKeys rest mem))
      (0,j,PUnit.unit) = _
    rw [sum_col _ _ (fun a : Fin 2048 => if j.val = 1 ∧ (a.val = 0 ∨ a.val = 2) then 2^20 else 0)
      (fun a => square_value rest _ _ _ (all_keys rest mem sample a j)), sum_even 2048 (by norm_num)]
    norm_num

/-! ### Reciprocal square roots -/

theorem inverse_value (rest : Algebra Ext) (count total : ℝ) (hc : count ≠ 0) (pos : 0 < total / count + 0.000001) :
    inverse rest count (Ext.fin total) = nearestIn f24 (1 / Real.sqrt (total / count + 0.000001)) := by
  show back.unary (some .fp32) .rsqrt (back.binary (some .fp32) .real .add
    (back.binary (some .fp32) .real .div (Ext.fin total) (back.literal (some .fp32) .real count))
    (back.literal (some .fp32) .real 0.000001)) = _
  rw [back_literal, back_literal, back_div _ _ hc, back_add, back_rsqrt, if_neg (not_lt.mpr pos.le),
    if_neg pos.ne']

/-- `1/√y` rounds to `2^(e+1)` when it lies within half a unit below it. -/
theorem round_top (e : ℤ) (he : -90 ≤ e) (he' : e ≤ 90) (x : ℝ)
    (lo : (2 : ℝ) ^ (e + 1) - (2 : ℝ) ^ (e - 24) < x) (hi : x < (2 : ℝ) ^ (e + 1)) :
    nearestIn f24 x = Ext.fin ((2 : ℝ) ^ (e + 1)) := by
  have p1 : (2 : ℝ) ^ (e + 1) = 2 * (2 : ℝ) ^ e := by rw [zpow_add₀ (by norm_num)]; ring
  have p24 : (2 : ℝ) ^ (e - 24) = (2 : ℝ) ^ e / 2 ^ 24 := by
    rw [zpow_sub₀ (by norm_num)]; norm_num
  have pe : 0 < (2 : ℝ) ^ e := zpow_pos (by norm_num) e
  have bot : (2 : ℝ) ^ e ≤ x := by rw [p1, p24] at lo; nlinarith
  have xpos : 0 < x := lt_of_lt_of_le pe bot
  have q : (2 : ℝ) ^ (e - ((24 : ℕ) - 1 : ℤ)) = (2 : ℝ) ^ e / 2 ^ 23 := by
    rw [show e - ((24 : ℕ) - 1 : ℤ) = e - 23 by push_cast; ring, zpow_sub₀ (by norm_num)]; norm_num
  have lo' := lo
  rw [p1, p24] at lo'
  have hi' := hi
  rw [p1] at hi'
  have key : x / ((2 : ℝ) ^ e / 2 ^ 23) = x * 2 ^ 23 / (2 : ℝ) ^ e := by field_simp
  have u : x * 2 ^ 23 / (2 : ℝ) ^ e < 2 ^ 24 := by rw [div_lt_iff₀ pe]; nlinarith
  have v : 2 ^ 24 - 1 / 2 < x * 2 ^ 23 / (2 : ℝ) ^ e := by rw [lt_div_iff₀ pe]; nlinarith
  have r := roundP_at (p := 24) e bot hi (2 ^ 24) (by
    apply rne_unique
    left
    rw [q, key, abs_lt]
    push_cast
    constructor <;> linarith)
  rw [nearestIn_mid f24 x ?_ ?_ (by norm_num) (by norm_num [Format.jmin]), r, q, p1]
  · push_cast; ring
  · rw [abs_of_pos xpos]
    exact le_trans (zpow_le_zpow_right₀ (by norm_num) (by omega)) bot
  · rw [abs_of_pos xpos]
    exact le_trans hi.le (zpow_le_zpow_right₀ (by norm_num) (by omega))

theorem rsqrt_bounds (V t h : ℝ) (ht : 0 < t - h) (hh : 0 < h) (hV : 0 < V)
    (lo : (1 / t) ^ 2 < V) (hi : V < (1 / (t - h)) ^ 2) :
    t - h < 1 / Real.sqrt V ∧ 1 / Real.sqrt V < t := by
  have tpos : 0 < t := by linarith
  have sq : 0 < Real.sqrt V := Real.sqrt_pos.mpr hV
  constructor
  · have s : Real.sqrt V < 1 / (t - h) := (Real.sqrt_lt' (by positivity)).mpr hi
    exact (lt_one_div sq ht).mp s
  · have s : 1 / t < Real.sqrt V := (Real.lt_sqrt (by positivity)).mpr lo
    exact (one_div_lt tpos sq).mp s

theorem inverse_original (rest : Algebra Ext) :
    inverse rest 128 (Ext.fin (2^21)) = Ext.fin (1 / 128) := by
  rw [inverse_value rest _ _ (by norm_num) (by norm_num)]
  obtain ⟨lo, hi⟩ := rsqrt_bounds ((2^21 : ℝ) / 128 + 0.000001) ((2 : ℝ) ^ ((-8 : ℤ) + 1))
    ((2 : ℝ) ^ ((-8 : ℤ) - 24)) (by norm_num) (by positivity) (by norm_num) (by norm_num) (by norm_num)
  rw [round_top (-8) (by norm_num) (by norm_num) _ lo hi]
  norm_num

theorem inverse_candidate (rest : Algebra Ext) :
    inverse rest 2048 (Ext.fin (2^21)) = Ext.fin (1 / 32) := by
  rw [inverse_value rest _ _ (by norm_num) (by norm_num)]
  obtain ⟨lo, hi⟩ := rsqrt_bounds ((2^21 : ℝ) / 2048 + 0.000001) ((2 : ℝ) ^ ((-6 : ℤ) + 1))
    ((2 : ℝ) ^ ((-6 : ℤ) - 24)) (by norm_num) (by positivity) (by norm_num) (by norm_num) (by norm_num)
  rw [round_top (-6) (by norm_num) (by norm_num) _ lo hi]
  norm_num

theorem inverse_zero (rest : Algebra Ext) (count : ℝ) (hc : count ≠ 0) :
    ∃ y, inverse rest count (Ext.fin 0) = Ext.fin y := by
  rw [inverse_value rest _ _ hc (by norm_num)]
  exact nearestIn_finite f24 (by norm_num) (by norm_num [Format.tinyExp]) _ (by
    rw [zero_div, zero_add, abs_of_pos (by positivity)]
    have : Real.sqrt (0.000001 : ℝ) = 1 / 1000 := by
      rw [Real.sqrt_eq_iff_mul_self_eq (by norm_num) (by norm_num)]; norm_num
    rw [this]; norm_num)

/-! ### Normalised tiles -/

def normWord (candidate : Bool) : ℝ := if candidate then 64 else 16

theorem apply_zero (rest : Algebra Ext) (inv : Ext) (hinv : ∃ y, inv = Ext.fin y) :
    applyNorm rest (Ext.fin 0) inv (Ext.fin 2) = Ext.fin 0 := by
  obtain ⟨y, rfl⟩ := hinv
  show back.cast none .real .bf16 (back.binary (some .fp32) .real .mul
    (back.binary (some .fp32) .real .mul (Ext.fin 0) (Ext.fin y)) (Ext.fin 2)) = _
  rw [back_mul, back_mul, back_store]; simp [nearestIn_zero]

theorem apply_lane (rest : Algebra Ext) (candidate : Bool) :
    applyNorm rest (Ext.fin 1024) (inverse rest (if candidate then 2048 else 128) (Ext.fin (2^21))) (Ext.fin 2) =
      Ext.fin (normWord candidate) := by
  cases candidate
  · show back.cast none .real .bf16 (back.binary (some .fp32) .real .mul
      (back.binary (some .fp32) .real .mul (Ext.fin 1024) (inverse rest 128 (Ext.fin (2^21)))) (Ext.fin 2)) = _
    rw [inverse_original, back_mul, back_mul, back_store]
    norm_num [normWord]
    exact near8 1 4 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · show back.cast none .real .bf16 (back.binary (some .fp32) .real .mul
      (back.binary (some .fp32) .real .mul (Ext.fin 1024) (inverse rest 2048 (Ext.fin (2^21)))) (Ext.fin 2)) = _
    rw [inverse_candidate, back_mul, back_mul, back_store]
    norm_num [normWord]
    exact near8 1 6 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

theorem inverse_finite (rest : Algebra Ext) (candidate : Bool) (P : Prop) [Decidable P] :
    ∃ y, inverse rest (if candidate then 2048 else 128) (Ext.fin (if P then 2^21 else 0)) = Ext.fin y := by
  by_cases hP : P
  · rw [if_pos hP]
    cases candidate
    · exact ⟨_, inverse_original rest⟩
    · exact ⟨_, inverse_candidate rest⟩
  · rw [if_neg hP]
    exact inverse_zero rest _ (by cases candidate <;> norm_num)

theorem normalized_query (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (r : Fin 16) (l : Fin 128) :
    normalizedQuery rest candidate mem 0 (r,l,PUnit.unit) =
      Ext.fin (if r.val = 1 ∧ l.val < 2 then normWord candidate else 0) := by
  show applyNorm rest (loadedQuery rest mem 0 (r,l,PUnit.unit))
    (inverse rest (if candidate then 2048 else 128) (queryTotal rest candidate mem 0 r))
    (loadedWeight rest "qw" mem l) = _
  rw [loaded_query rest mem sample, query_total rest candidate mem sample,
    weight_two rest mem "qw" sample.queryWeight]
  by_cases h : r.val = 1 ∧ l.val < 2
  · rw [if_pos h, if_pos h, if_pos h.1]
    exact apply_lane rest candidate
  · rw [if_neg h, if_neg h]
    exact apply_zero rest _ (inverse_finite rest candidate _)

theorem normalized_key (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (l : Fin 128) (j : Fin 16) :
    normalizedKey rest candidate mem 0 (l,j,PUnit.unit) =
      Ext.fin (if j.val = 1 ∧ (l.val = 0 ∨ l.val = 2) then normWord candidate else 0) := by
  show applyNorm rest (loadedKey rest mem 0 (l,j,PUnit.unit))
    (inverse rest (if candidate then 2048 else 128) (keyTotal rest candidate mem 0 j))
    (loadedWeight rest "kw" mem l) = _
  rw [loaded_key rest mem sample, key_total rest candidate mem sample,
    weight_two rest mem "kw" sample.keyWeight]
  by_cases h : j.val = 1 ∧ (l.val = 0 ∨ l.val = 2)
  · rw [if_pos h, if_pos h, if_pos h.1]
    exact apply_lane rest candidate
  · rw [if_neg h, if_neg h]
    exact apply_zero rest _ (inverse_finite rest candidate _)

end
end VeriTile.Triton.FP.QKNormDimension.Rounded

