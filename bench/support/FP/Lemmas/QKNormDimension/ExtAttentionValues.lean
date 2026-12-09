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
set_option autoImplicit false
/-! Output row 1, lane 0 of head 0 on the counterexample memory.

Row 1 sees keys 0 and 1. Key 0 scores `0`. Key 1 scores `16·16·c = 256c`
(about `22.6`) in the original and `64·64·c = 4096c` (about `362`) in the
candidate, where `c = 128^(-1/2)`. The only nonzero value is `v[0] = 1`, so the
output is the weight of key 0, `e/(1+e)` with `e = exp(-score)`, rounded. For
the original it is at least `2^-35`; for the candidate `exp(-362)` rounds to
zero in fp32 and the output is `0`. -/
namespace VeriTile.Triton.FP.QKNormDimension.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (c c_lo c_hi c_pos tiny_zero back_exp_fin rep)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

def row1 : Fin 16 := ⟨1, by decide⟩
def lane0 : Fin 128 := ⟨0, by decide⟩

theorem scale_c (rest : Algebra Ext) : OnExt.scale (profile rest) (dot rest) (dot_supported rest) = Ext.fin c := by
  simp only [OnExt.scale, profile, back_literal, back_pow _ _ (show (0:ℝ) < 128 by norm_num), back_widen]
  rfl

/-! ### Products and scores -/

theorem query_row (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (l : Fin 128) :
    normalizedQuery rest candidate mem 0 (row1,l,PUnit.unit) =
      Ext.fin (if l.val < 2 then normWord candidate else 0) := by
  rw [normalized_query rest candidate mem sample]
  simp [row1]

/-- The single nonzero product of row 1 sits in lane 0 of key 1. -/
theorem product (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (j : Fin 16) :
    dot rest (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0) (row1,j,PUnit.unit) =
      Ext.fin (if j.val = 1 then normWord candidate * normWord candidate else 0) := by
  have rep : nearestIn f24 (normWord candidate * normWord candidate) =
      Ext.fin (normWord candidate * normWord candidate) := by
    cases candidate
    · norm_num [normWord]; exact near24 1 8 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
    · norm_num [normWord]; exact near24 1 12 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  by_cases hj : j.val = 1
  · rw [if_pos hj]
    have h := dot_first (k := 127) (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0)
      row1 j (fun l => if l.val < 2 then normWord candidate else 0)
      (fun l => if j.val = 1 ∧ (l.val = 0 ∨ l.val = 2) then normWord candidate else 0)
      (query_row rest candidate mem sample) (fun l => normalized_key rest candidate mem sample l j)
      (by simp only [hj, Fin.val_zero, true_and, true_or, ↓reduceIte, Nat.zero_lt_two]; exact rep)
      (by
        intro t
        simp only [Fin.val_succ]
        split_ifs <;> (try simp only [false_or] at *) <;> first | omega | simp)
    simp only [hj, Fin.val_zero, true_and, true_or, ↓reduceIte, Nat.zero_lt_two] at h
    exact h
  · rw [if_neg hj]
    exact dot_zero _ _ row1 j (fun l => if l.val < 2 then normWord candidate else 0)
      (fun l => if j.val = 1 ∧ (l.val = 0 ∨ l.val = 2) then normWord candidate else 0)
      (query_row rest candidate mem sample) (fun l => normalized_key rest candidate mem sample l j)
      (by intro t; simp [hj])

def score (candidate : Bool) : ℝ := normWord candidate * normWord candidate * c

theorem score_row (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (j : Fin 16) :
    scores rest (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0) (row1,j,PUnit.unit) =
      if j.val = 0 then Ext.fin 0 else if j.val = 1 then Ext.fin (score candidate) else Ext.negInf := by
  have pr := product rest candidate mem sample j
  have rep8 : nearestIn f8 (normWord candidate * normWord candidate) =
      Ext.fin (normWord candidate * normWord candidate) := by
    cases candidate
    · norm_num [normWord]; exact near8 1 8 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
    · norm_num [normWord]; exact near8 1 12 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  show back.cast (some .fp32) .real .real (back.binary (some .fp32) .real .add
    (back.binary (some .fp32) .real .mul
      (back.cast (some .fp32) .bf16 .real (back.cast none .fp32 .bf16
        (dot rest (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0) (row1,j,PUnit.unit))))
      (OnExt.scale (profile rest) (dot rest) (dot_supported rest)))
    (if 1 < j.val then back.negInf else back.literal (some .fp32) .real 0)) = _
  rw [pr, scale_c]
  by_cases h0 : j.val = 0
  · rw [if_neg (by omega), if_neg (by omega), if_pos h0, back_cast16, nearestIn_zero, back_widen, back_mul,
      back_literal, back_add, back_widen]
    norm_num
  · by_cases h1 : j.val = 1
    · rw [if_pos h1, if_neg (by omega), if_neg h0, if_pos h1, back_cast16, rep8, back_widen, back_mul,
        back_literal, back_add, back_widen, add_zero]
      rfl
    · rw [if_neg h1, if_pos (by omega), if_neg h0, if_neg h1, back_cast16, nearestIn_zero, back_widen, back_mul,
        back_negInf, back_add_negInf, back_cast_negInf]

/-! ### Row maximum -/

theorem foldl_max_hit (b : ℝ) : ∀ (l : List Ext) (x : Ext),
    (∀ y ∈ l, y = .negInf ∨ ∃ z ≤ b, y = .fin z) → (x = .negInf ∨ ∃ z ≤ b, x = .fin z) →
      (x = .fin b ∨ Ext.fin b ∈ l) → l.foldl Ext.maxNum x = .fin b := by
  intro l
  induction l with
  | nil =>
    intro x _ _ hit
    rcases hit with h | h
    · exact h
    · simp at h
  | cons y ys ih =>
    intro x hl hx hit
    rw [List.foldl_cons]
    have hy := hl y (List.mem_cons_self ..)
    have bound : Ext.maxNum x y = .negInf ∨ ∃ z ≤ b, Ext.maxNum x y = .fin z := by
      rcases hx with rfl | ⟨u, hu, rfl⟩ <;> rcases hy with rfl | ⟨v, hv, rfl⟩
      · left; simp [Ext.maxNum, Ext.lt]
      · right; exact ⟨v, hv, by simp [Ext.maxNum, Ext.lt]⟩
      · right; exact ⟨u, hu, by simp [Ext.maxNum, Ext.lt]⟩
      · right
        by_cases uv : u < v
        · exact ⟨v, hv, by simp [Ext.maxNum, Ext.lt, uv]⟩
        · exact ⟨u, hu, by simp [Ext.maxNum, Ext.lt, uv]⟩
    apply ih _ (fun z hz => hl z (List.mem_cons_of_mem _ hz)) bound
    rcases hit with rfl | hmem
    · left
      rcases hy with rfl | ⟨v, hv, rfl⟩
      · simp [Ext.maxNum, Ext.lt]
      · simp [Ext.maxNum, Ext.lt, not_lt.mpr hv]
    · rcases List.mem_cons.mp hmem with e | e
      · left
        subst e
        rcases hx with rfl | ⟨u, hu, rfl⟩
        · simp [Ext.maxNum, Ext.lt]
        · rcases hu.lt_or_eq with lt | eq
          · simp [Ext.maxNum, Ext.lt, lt]
          · subst eq; simp [Ext.maxNum, Ext.lt]
      · right; exact e

theorem max_second {n : Nat} (xs : Values Ext .real [n+2,n+2]) (i : TileIndex [n+2,1]) (b : ℝ)
    (h : ∀ k : Fin (n+2), xs (TileShape.replaceAxisIndex [n+2,n+2] 1 i k) = .negInf ∨
      ∃ z ≤ b, xs (TileShape.replaceAxisIndex [n+2,n+2] 1 i k) = .fin z)
    (h1 : xs (TileShape.replaceAxisIndex [n+2,n+2] 1 i (Fin.succ (0 : Fin (n+1)))) = .fin b) :
    back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true xs i = .fin b := by
  show pickFold Ext.maxNum .negInf ((List.finRange (n+2)).map
    (axisLanes [n+2,n+2] 1 Bool.true xs i)) = _
  rw [List.finRange_succ]
  show List.foldl Ext.maxNum (axisLanes [n+2,n+2] 1 Bool.true xs i (0 : Fin (n+2))) _ = _
  apply foldl_max_hit b _ _ _ (h 0)
  · right
    exact List.mem_map.mpr ⟨Fin.succ (0 : Fin (n+1)),
      List.mem_map.mpr ⟨0, List.mem_finRange _, rfl⟩, h1⟩
  · intro y hy
    obtain ⟨k, -, rfl⟩ := List.mem_map.mp hy
    exact h k

theorem score_pos (candidate : Bool) : 0 < score candidate := by
  have := c_pos
  unfold score normWord
  cases candidate <;> norm_num <;> positivity

theorem row_max (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) :
    back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true
      (scores rest (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0))
      (row1,0,PUnit.unit) = Ext.fin (score candidate) := by
  have pos := score_pos candidate
  apply max_second (n := 14) _ _ _
  · intro k
    show scores rest _ _ (row1,k,PUnit.unit) = _ ∨ ∃ z ≤ score candidate, scores rest _ _ (row1,k,PUnit.unit) = _
    rw [score_row rest candidate mem sample]
    split_ifs
    · right; exact ⟨0, pos.le, rfl⟩
    · right; exact ⟨_, le_refl _, rfl⟩
    · left; rfl
  · show scores rest _ _ (row1,Fin.succ (0 : Fin 15),PUnit.unit) = _
    rw [score_row rest candidate mem sample]
    rfl

/-! ### Weights -/

abbrev L : ℝ := 1.4426950408889634

def weight (candidate : Bool) : Ext := nearestIn f24 ((2 : ℝ) ^ ((0 + -score candidate) * L))

theorem exponent_row (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (j : Fin 16) :
    exponentials rest (scores rest (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0))
      (row1,j,PUnit.unit) =
      if j.val = 0 then weight candidate else if j.val = 1 then Ext.fin 1 else Ext.fin 0 := by
  show back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
    (scores rest (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0) (row1,j,PUnit.unit))
    (back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true
      (scores rest (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0))
      (row1,0,PUnit.unit))) = _
  rw [row_max rest candidate mem sample, score_row rest candidate mem sample]
  by_cases h0 : j.val = 0
  · rw [if_pos h0, if_pos h0, back_sub, back_exp_fin]; rfl
  · by_cases h1 : j.val = 1
    · rw [if_neg h0, if_pos h1, if_neg h0, if_pos h1, back_sub, add_neg_cancel, back_exp_zero]
    · rw [if_neg h0, if_neg h1, if_neg h0, if_neg h1, back_sub_negInf, back_exp_negInf]

theorem sum_first_two (E : ℝ) :
    (∑ k : Fin 16, if k.val = 0 then E else if k.val = 1 then (1 : ℝ) else 0) = E + 1 := by
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ]
  simp [Fin.succ]

theorem probability_row (rest : Algebra Ext) (candidate : Bool) (mem : RegionName → Nat → Cell Ext)
    (sample : SampleMemory mem) (E : ℝ) (hE : weight candidate = Ext.fin E) (pos : 0 < E + 1) (j : Fin 16) :
    probabilities rest (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0) (row1,j,PUnit.unit) =
      nearestIn f8 ((if j.val = 0 then E else if j.val = 1 then 1 else 0) / (E + 1)) := by
  have ex : ∀ k : Fin 16, exponentials rest
      (scores rest (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0)) (row1,k,PUnit.unit) =
      Ext.fin (if k.val = 0 then E else if k.val = 1 then 1 else 0) := by
    intro k
    rw [exponent_row rest candidate mem sample]
    split_ifs <;> first | exact hE | rfl
  have sum : back.reduceSum (some .fp32) (shape := [16,16]) 1 Bool.true
      (exponentials rest (scores rest (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0)))
      (row1,0,PUnit.unit) = Ext.fin (E + 1) := by
    rw [sum_row _ _ (fun k : Fin 16 => if k.val = 0 then E else if k.val = 1 then 1 else 0) (fun k => ex k),
      sum_first_two]
  show back.cast none .real .bf16 (back.binary (some .fp32) .real .div
    (exponentials rest (scores rest (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0))
      (row1,j,PUnit.unit))
    (back.reduceSum (some .fp32) (shape := [16,16]) 1 Bool.true
      (exponentials rest (scores rest (normalizedQuery rest candidate mem 0) (normalizedKey rest candidate mem 0)))
      (row1,0,PUnit.unit))) = _
  rw [sum, ex, back_div _ _ pos.ne', back_store]

/-! ### Bounds on the weight of key 0 -/

theorem original_weight : ∃ E, weight Bool.false = Ext.fin E ∧ (2 : ℝ) ^ (-34 : ℤ) ≤ E ∧ E ≤ 1 := by
  have lo := c_lo
  have hi := c_hi
  have s : score Bool.false = 256 * c := by unfold score normWord; norm_num
  have up : (2 : ℝ) ^ ((0 + -score Bool.false) * L) ≤ 1 := by
    apply Real.rpow_le_one_of_one_le_of_nonpos (by norm_num)
    rw [s]; norm_num; positivity
  have down : (2 : ℝ) ^ (-34 : ℤ) ≤ (2 : ℝ) ^ ((0 + -score Bool.false) * L) := by
    rw [← Real.rpow_intCast]
    apply Real.rpow_le_rpow_of_exponent_le (by norm_num)
    rw [s]; push_cast; unfold L; linarith
  obtain ⟨E, hE, h1, h2⟩ := near_in f24 (by norm_num) (by norm_num) (by norm_num [Format.jmin])
    (lo := (2 : ℝ) ^ (-34 : ℤ)) (hi := 1)
    (rep 24 (by norm_num) 1 (-34) (by norm_num) _ (by norm_num))
    (rep 24 (by norm_num) 1 0 (by norm_num) _ (by norm_num))
    (zpow_le_zpow_right₀ (by norm_num) (by norm_num)) (by norm_num) down up
  exact ⟨E, hE, h1, h2⟩

theorem candidate_weight : weight Bool.true = Ext.fin 0 := by
  have lo := c_lo
  have s : score Bool.true = 4096 * c := by unfold score normWord; norm_num
  apply tiny_zero (Real.rpow_pos_of_pos (by norm_num) _)
  have mono : (2 : ℝ) ^ ((0 + -score Bool.true) * L) ≤ (2 : ℝ) ^ (((-200 : ℤ) : ℝ)) :=
    Real.rpow_le_rpow_of_exponent_le (by norm_num) (by rw [s]; push_cast; unfold L; linarith)
  rwa [Real.rpow_intCast] at mono

/-! ### The output -/

theorem value_col (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem) (j : Fin 16) :
    OnExt.vValues mem 16 128 0 (j,lane0,PUnit.unit) = Ext.fin (if j.val = 0 then 1 else 0) := by
  have e : ((0*16+j.val)*128+lane0.val = 0) ↔ j.val = 0 := by simp [lane0]
  show Cell.read .bf16 (mem "v" ((0*16+j.val)*128+lane0.val)) = _
  rw [sample.value]
  simp only [Cell.read, e, dite_true]

theorem dot_head {m k n : Nat} (a : Values Ext .bf16 [m,k+1]) (b : Values Ext .bf16 [k+1,n])
    (i : Fin m) (j : Fin n) (f g : Fin (k+1) → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (g t)) (s : ℝ)
    (r0 : nearestIn f24 (f 0 * g 0) = .fin s) (rp : nearestIn f24 s = .fin s)
    (zero : ∀ t : Fin k, f t.succ * g t.succ = 0) :
    VeriTile.Bench.RoundedExt.Single.dot a b (i,j,PUnit.unit) = Ext.fin s := by
  show (List.finRange (k+1)).foldl (fun acc t => fuse acc (a (i,t,PUnit.unit)) (b (t,j,PUnit.unit)))
    (N.round none none .fp32 0) = _
  rw [seed_zero, List.finRange_succ, List.foldl_cons, ha, hb, fuse_fin, zero_add, r0]
  apply chain_keep _ _ f g ha hb _ _ rp
  intro t ht
  obtain ⟨u, -, rfl⟩ := List.mem_map.mp ht
  exact zero u

/-- The candidate stores `0`. -/
theorem candidate_output (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem) :
    result rest mem 0 (normalizedQuery rest Bool.true mem 0) (normalizedKey rest Bool.true mem 0)
      (row1,lane0,PUnit.unit) = Ext.fin 0 := by
  have prob := probability_row rest Bool.true mem sample 0 candidate_weight (by norm_num)
  show back.cast none .fp32 .bf16 (VeriTile.Bench.RoundedExt.Single.dot (probabilities rest (normalizedQuery rest Bool.true mem 0)
    (normalizedKey rest Bool.true mem 0)) (OnExt.vValues mem 16 128 0) (row1,lane0,PUnit.unit)) = _
  rw [dot_zero _ _ row1 lane0 (fun k : Fin 16 => if k.val = 1 then 1 else 0)
    (fun k : Fin 16 => if k.val = 0 then 1 else 0) ?_ (value_col mem sample) ?_, back_cast16, nearestIn_zero]
  · intro k
    show _ = Ext.fin (if k.val = 1 then (1:ℝ) else 0)
    rw [prob]
    by_cases h0 : k.val = 0
    · rw [if_pos h0, if_neg (by omega), zero_div, nearestIn_zero]
    · by_cases h1 : k.val = 1
      · rw [if_neg h0, if_pos h1]; norm_num; exact one8
      · rw [if_neg h0, if_neg h1, zero_div, nearestIn_zero]
  · intro k
    by_cases h0 : k.val = 0 <;> simp [h0]

theorem small24 : roundP 24 ((2 : ℝ) ^ (-35 : ℤ)) = (2 : ℝ) ^ (-35 : ℤ) :=
  rep 24 (by norm_num) 1 (-35) (by norm_num) _ (by norm_num)
theorem small8 : roundP 8 ((2 : ℝ) ^ (-35 : ℤ)) = (2 : ℝ) ^ (-35 : ℤ) :=
  rep 8 (by norm_num) 1 (-35) (by norm_num) _ (by norm_num)
theorem one24r : roundP 24 (1 : ℝ) = 1 := rep 24 (by norm_num) 1 0 (by norm_num) _ (by norm_num)
theorem one8r : roundP 8 (1 : ℝ) = 1 := rep 8 (by norm_num) 1 0 (by norm_num) _ (by norm_num)
theorem half8r : roundP 8 (1 / 2 : ℝ) = 1 / 2 := rep 8 (by norm_num) 1 (-1) (by norm_num) _ (by norm_num)

/-- The original stores a value of at least `2^-35`. -/
theorem original_output (rest : Algebra Ext) (mem : RegionName → Nat → Cell Ext) (sample : SampleMemory mem) :
    ∃ z, result rest mem 0 (normalizedQuery rest Bool.false mem 0) (normalizedKey rest Bool.false mem 0)
      (row1,lane0,PUnit.unit) = Ext.fin z ∧ (2 : ℝ) ^ (-35 : ℤ) ≤ z := by
  obtain ⟨E, hE, e1, e2⟩ := original_weight
  have t34 : (2 : ℝ) ^ (-34 : ℤ) = 2 * (2 : ℝ) ^ (-35 : ℤ) := by norm_num
  have t35 : 0 < (2 : ℝ) ^ (-35 : ℤ) := two_zpow_pos _
  have pos : 0 < E + 1 := by linarith
  have prob := probability_row rest Bool.false mem sample E hE pos
  have tiny : (2 : ℝ) ^ (-100 : ℤ) ≤ (2 : ℝ) ^ (-35 : ℤ) := zpow_le_zpow_right₀ (by norm_num) (by norm_num)
  obtain ⟨y0, hy0, a0, b0⟩ := near_in f8 (by norm_num) (by norm_num) (by norm_num [Format.jmin])
    small8 one8r tiny (by norm_num) (x := E / (E + 1))
    (by rw [le_div_iff₀ pos]; nlinarith) (by rw [div_le_one pos]; linarith)
  obtain ⟨y1, hy1, -, -⟩ := near_in f8 (by norm_num) (by norm_num) (by norm_num [Format.jmin])
    half8r one8r (by norm_num) (by norm_num) (x := 1 / (E + 1))
    (by rw [le_div_iff₀ pos]; linarith) (by rw [div_le_one pos]; linarith)
  have y0pos : 0 < y0 := lt_of_lt_of_le t35 a0
  have m0 : (2 : ℝ) ^ (-35 : ℤ) ≤ roundP 24 y0 := by
    have := roundP_mono (p := 24) (by norm_num) a0; rwa [small24] at this
  have m1 : roundP 24 y0 ≤ 1 := by
    have := roundP_mono (p := 24) (by norm_num) b0; rwa [one24r] at this
  have s0 : nearestIn f24 (y0 * 1) = Ext.fin (roundP 24 y0) := by
    rw [mul_one]
    exact nearestIn_mid f24 y0 (by rw [abs_of_pos y0pos]; linarith) (by rw [abs_of_pos y0pos]; linarith)
      (by norm_num) (by norm_num [Format.jmin])
  have srep : nearestIn f24 (roundP 24 y0) = Ext.fin (roundP 24 y0) := by
    have spos : 0 < roundP 24 y0 := lt_of_lt_of_le t35 m0
    rw [nearestIn_mid f24 _ (by rw [abs_of_pos spos]; linarith) (by rw [abs_of_pos spos]; linarith)
      (by norm_num) (by norm_num [Format.jmin])]
    exact congrArg Ext.fin (roundP_idem (by norm_num) y0)
  have entries : ∀ k : Fin 16, probabilities rest (normalizedQuery rest Bool.false mem 0)
      (normalizedKey rest Bool.false mem 0) (row1,k,PUnit.unit) =
      Ext.fin (if k.val = 0 then y0 else if k.val = 1 then y1 else 0) := by
    intro k
    rw [prob]
    by_cases h0 : k.val = 0
    · rw [if_pos h0, if_pos h0, hy0]
    · by_cases h1 : k.val = 1
      · rw [if_neg h0, if_pos h1, if_neg h0, if_pos h1, hy1]
      · rw [if_neg h0, if_neg h1, if_neg h0, if_neg h1, zero_div, nearestIn_zero]
  have d := dot_head (k := 15) _ _ row1 lane0 (fun k : Fin 16 => if k.val = 0 then y0 else if k.val = 1 then y1 else 0)
    (fun k : Fin 16 => if k.val = 0 then 1 else 0) entries (value_col mem sample) (roundP 24 y0)
    (by simpa using s0) srep (by intro t; simp)
  obtain ⟨z, hz, z1, -⟩ := near_in f8 (by norm_num) (by norm_num) (by norm_num [Format.jmin])
    small8 one8r tiny (by norm_num) m0 m1
  refine ⟨z, ?_, z1⟩
  show back.cast none .fp32 .bf16 (VeriTile.Bench.RoundedExt.Single.dot (probabilities rest (normalizedQuery rest Bool.false mem 0)
    (normalizedKey rest Bool.false mem 0)) (OnExt.vValues mem 16 128 0) (row1,lane0,PUnit.unit)) = _
  rw [d, back_cast16, hz]

end
end VeriTile.Triton.FP.QKNormDimension.Rounded

