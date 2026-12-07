import bench.support.FP.Rounded.SingleRows
import bench.bug_detection.tasks.attn_fa_bf16_accum.Proofs.FP.ExtRun
import bench.bug_detection.tasks.attn_fa_bf16_accum.IO
import bench.bug_detection.tasks.attn_fa_bf16_accum.FPEquiv
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
import bench.support.FP.Lemmas.Numerics.Constants
set_option autoImplicit false
/-! `attn_fa_bf16_accum` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Queries and keys are zero, every value element is `2^14`. In the last
row all `16384` positions get probability `2^-14`, so each key contributes
exactly `1`. The original accumulates in fp32 and stores `16384`. The candidate
accumulates in bf16: once the accumulator reaches `256`, adding one lands on
the midpoint `257` and rounds back to `256`, so it stores `256`. -/
namespace VeriTile.Bench.BugDetection.attn_fa_bf16_accum.Rounded
open VeriTile.Bench.Lemmas.FlashAttentionAccum VeriTile.Bench.Lemmas.FlashAttentionAccum.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.AttentionBF16Accum (source original_source candidate_source)
open VeriTile.Triton.FP.AttentionBF16Accum.Ported
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-! ### The backend's fp32 matrix product -/

def bundle : Bundle := ⟨back, dot32, ok32, Single.dot, fun p _ _ _ a b => Single.dot_supported p a b⟩

/-! ### The witness -/

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

/-- Queries and keys are zero; every value element is `2^14`. -/
def start : State Ext where
  mem := fun q _ => if q = "v" then Cell.mk .bf16 (Ext.fin 16384) else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i)))
  · exact fun _ => Ext.fin 0
  · exact fun _ => Ext.fin 0
  · exact fun _ => Ext.fin 16384

def bounds (q : RegionName) : Nat :=
  if q ∈ (IO.FP.io Ext).buffers then (if q = "probabilities" then 268435456 else 2097152) else 0

theorem q_bound : bounds "q" = 2097152 := by simp [bounds, IO.FP.io, IO.core]
theorem k_bound : bounds "k" = 2097152 := by simp [bounds, IO.FP.io, IO.core]
theorem v_bound : bounds "v" = 2097152 := by simp [bounds, IO.FP.io, IO.core]
theorem out_bound : bounds "out" = 2097152 := by simp [bounds, IO.FP.io, IO.core]
theorem p_bound : bounds "probabilities" = 268435456 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    exact if_neg outside
  · intro i j _
    fin_cases i
    · change TileIndex [2097152] at j
      change TileShape.linearIndex [2097152] j < bounds "q"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,q_bound] using j.1.isLt
    · change TileIndex [2097152] at j
      change TileShape.linearIndex [2097152] j < bounds "k"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,k_bound] using j.1.isLt
    · change TileIndex [2097152] at j
      change TileShape.linearIndex [2097152] j < bounds "v"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,v_bound] using j.1.isLt
  · intro o j _
    have index : o = (0 : Fin 1) := Fin.eq_zero o
    subst o
    change TileIndex [2097152] at j
    change TileShape.linearIndex [2097152] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,out_bound] using j.1.isLt
  · intro k j _
    have index : k = (0 : Fin 1) := Fin.eq_zero k
    subst k
    change TileIndex [268435456] at j
    change TileShape.linearIndex [268435456] j < bounds "probabilities"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,p_bound] using j.1.isLt

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact ⟨0, rfl, by norm_num [standardBound]⟩
  · exact ⟨0, rfl, by norm_num [standardBound]⟩
  · exact ⟨16384, rfl, by norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  · rfl
  · rfl
  · rfl

/-! ### Scores and probabilities, for any sequence length `n + 1` -/

theorem tf_zero : nearestIn f11w 0 = Ext.fin 0 := nearestIn_zero _

theorem q_zero (n : Nat) (i : TileIndex [n+1,width]) : qValues bundle (n+1) start.mem i = Ext.fin 0 := by
  simp [qValues, bundle, start, Cell.read, back_widen]
theorem k_zero (n : Nat) (i : TileIndex [width,n+1]) : kValues bundle (n+1) start.mem i = Ext.fin 0 := by
  simp [kValues, bundle, start, Cell.read, back_widen]
theorem v_value (n : Nat) (i : TileIndex [n+1,width]) : vValues bundle (n+1) start.mem i = Ext.fin 16384 := by
  simp [vValues, bundle, start, Cell.read, back_widen]

theorem scale_fin : ∃ c : ℝ, scale bundle = Ext.fin c := by
  refine ⟨(128 : ℝ) ^ (-1 / 2 : ℝ), ?_⟩
  simp only [scale, VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph.OnExt.scale, bundle, back_literal, back_pow _ _ (show (0:ℝ) < 128 by norm_num), back_widen]

theorem score_value (n : Nat) (r j : Fin (n+1)) :
    scores bundle (n+1) start.mem (r,j,PUnit.unit) = if r.val < j.val then Ext.negInf else Ext.fin 0 := by
  obtain ⟨c, hc⟩ := scale_fin
  have product : bundle.dot32 (qValues bundle (n+1) start.mem) (kValues bundle (n+1) start.mem)
      (r,j,PUnit.unit) = Ext.fin ((width : ℝ) * 0) :=
    dot32_const _ _ r j (fun _ => 0) (fun _ => 0) 0 (fun _ => q_zero n _) (fun _ => k_zero n _)
      (fun _ => tf_zero) (fun _ => tf_zero) (fun _ => mul_zero _)
      (fun m _ => by rw [mul_zero]; exact nearestIn_zero _)
  simp only [scores, scaledScores, product, hc, mul_zero]
  show back.cast p32 .real .real (back.binary p32 .real .add
    (back.binary p32 .real .mul (back.cast p32 .real .real (Ext.fin 0)) (Ext.fin c))
    (if r.val < j.val then back.negInf else back.literal p32 .real 0)) = _
  rw [back_widen, back_mul, zero_mul]
  split_ifs
  · rw [back_negInf, back_add_negInf, back_cast_negInf]
  · rw [back_literal, back_add, add_zero, back_widen]

/-- In the last row nothing is masked: every exponential is one. -/
theorem exp_last (n : Nat) (j : Fin (n+1)) :
    exponentials bundle (n+1) start.mem (Fin.last n,j,PUnit.unit) = Ext.fin 1 := by
  have unmasked (k : Fin (n+1)) : ¬ (Fin.last n).val < k.val := by
    have := k.isLt; simp only [Fin.val_last]; omega
  have maximum : back.reduceMax (some .fp32) (shape := [n+1,n+1]) 1 Bool.true
      (scores bundle (n+1) start.mem) (Fin.last n,(0 : Fin 1),PUnit.unit) = Ext.fin 0 := by
    apply max_row_le
    · show scores bundle (n+1) start.mem (Fin.last n,(0 : Fin (n+1)),PUnit.unit) = _
      rw [score_value, if_neg (unmasked _)]
    · intro k
      refine Or.inr ⟨0, le_rfl, ?_⟩
      show scores bundle (n+1) start.mem (Fin.last n,k,PUnit.unit) = _
      rw [score_value, if_neg (unmasked _)]
  show back.unary p32 .exp (back.binary p32 .real .sub (scores bundle (n+1) start.mem (Fin.last n,j,PUnit.unit))
    (back.reduceMax p32 (shape := [n+1,n+1]) 1 Bool.true (scores bundle (n+1) start.mem)
      (Fin.last n,(0 : Fin 1),PUnit.unit))) = _
  rw [maximum, score_value, if_neg (unmasked _), back_sub, add_neg_cancel, back_exp_zero]

theorem probability_last (n : Nat) (j : Fin (n+1)) :
    probabilities bundle (n+1) start.mem (Fin.last n,j,PUnit.unit) = Ext.fin (1 / ((n : ℝ) + 1)) := by
  have sum : back.reduceSum (some .fp32) (shape := [n+1,n+1]) 1 Bool.true
      (exponentials bundle (n+1) start.mem) (Fin.last n,(0 : Fin 1),PUnit.unit) =
        Ext.fin (∑ _k : Fin (n+1), (1 : ℝ)) := by
    apply sum_row
    intro k
    show exponentials bundle (n+1) start.mem (Fin.last n,k,PUnit.unit) = _
    exact exp_last n k
  have nz : ((n : ℝ) + 1) ≠ 0 := by positivity
  show back.binary p32 .real .div (exponentials bundle (n+1) start.mem (Fin.last n,j,PUnit.unit))
    (back.reduceSum p32 (shape := [n+1,n+1]) 1 Bool.true (exponentials bundle (n+1) start.mem)
      (Fin.last n,(0 : Fin 1),PUnit.unit)) = _
  rw [sum, exp_last]
  simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
  push_cast
  rw [back_div _ _ nz]

/-! ### The original stores `16384` -/

/-- `2^-14`. -/
def tiny : ℝ := 1 / 16384

theorem tiny_tf : nearestIn f11w tiny = Ext.fin tiny := by
  have h := nearestIn_rep f11w (by norm_num) 1 (-14) (by norm_num) (by norm_num [Format.jmin]) (by norm_num)
  have e : ((1 : ℤ) : ℝ) * (2 : ℝ) ^ (-14 : ℤ) = tiny := by norm_num [tiny]
  rw [e] at h; exact h

theorem big_tf : nearestIn f11w 16384 = Ext.fin 16384 := by
  have h := nearestIn_rep f11w (by norm_num) 1 14 (by norm_num) (by norm_num [Format.jmin]) (by norm_num)
  have e : ((1 : ℤ) : ℝ) * (2 : ℝ) ^ (14 : ℤ) = 16384 := by norm_num
  rw [e] at h; exact h

theorem count24 (m : ℕ) (hm : m ≤ 16384) : nearestIn f24 ((m : ℝ) * 1) = Ext.fin ((m : ℝ) * 1) := by
  have le : (m : ℝ) ≤ 16384 := by exact_mod_cast hm
  exact near24 (m : ℤ) 0 (by rw [abs_of_nonneg (by positivity)]; norm_num; omega) (by norm_num)
    (by rw [abs_of_nonneg (by positivity)]; push_cast; norm_num; linarith) _ (by push_cast; ring)

theorem original_last (n : Nat) (hn : n + 1 = 16384) :
    originalResult bundle (n+1) start.mem (Fin.last n,(0 : Fin width),PUnit.unit) = Ext.fin 16384 := by
  have cast : ((n : ℝ) + 1) = 16384 := by exact_mod_cast hn
  have product : bundle.dot32 (probabilities bundle (n+1) start.mem) (vValues bundle (n+1) start.mem)
      (Fin.last n,(0 : Fin width),PUnit.unit) = Ext.fin (((n+1 : ℕ) : ℝ) * 1) :=
    dot32_const _ _ (Fin.last n) (0 : Fin width) (fun _ => tiny) (fun _ => 16384) 1
      (fun t => by rw [probability_last, cast]; rfl) (fun t => v_value n _)
      (fun _ => tiny_tf) (fun _ => big_tf) (fun _ => by norm_num [tiny])
      (fun m hm => count24 m (by omega))
  show back.cast none .real .bf16 (bundle.dot32 (probabilities bundle (n+1) start.mem)
    (vValues bundle (n+1) start.mem) (Fin.last n,(0 : Fin width),PUnit.unit)) = _
  rw [product, back_cast16, mul_one]
  push_cast
  rw [cast]
  exact near8 1 14 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

/-! ### The candidate stores `256` -/

theorem tiny8 : nearestIn f8 tiny = Ext.fin tiny :=
  near8 1 (-14) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [tiny])

theorem count8 (m : ℕ) (hm : m ≤ 256) : nearestIn f8 (m : ℝ) = Ext.fin (m : ℝ) := by
  have le : (m : ℝ) ≤ 256 := by exact_mod_cast hm
  exact near8 (m : ℤ) 0 (by rw [abs_of_nonneg (by positivity)]; norm_num; omega) (by norm_num)
    (by rw [abs_of_nonneg (by positivity)]; push_cast; norm_num; linarith) _ (by push_cast; ring)

alias log_257 := VeriTile.Bench.Lemmas.Numerics.log2_abs_257

/-- `257` is the midpoint of `256` and `258`; ties go to the even significand. -/
theorem near_257 : nearestIn f8 257 = Ext.fin 256 := by
  have j : lastBit 8 (257 : ℝ) = 1 := by unfold lastBit; rw [log_257]; norm_num
  have h : rne ((257 : ℝ) / (2 : ℝ) ^ (1 : ℤ)) = 128 :=
    rne_unique _ _ (Or.inr ⟨by norm_num, by decide⟩)
  have r : roundP 8 257 = 256 := by unfold roundP; rw [j, h]; norm_num
  rw [nearestIn_mid f8 257 (by rw [abs_of_pos (by norm_num)]; norm_num)
    (by rw [abs_of_pos (by norm_num)]; norm_num) (by norm_num) (by norm_num [Format.jmin]), r]

/-- One bf16 accumulation step in the last row: add one, saturating at `256`. -/
theorem step_last (n : Nat) (mem : RegionName → Nat → Cell Ext) (key m : Nat)
    (prob : mem "probabilities" (n*(n+1)+key) = Cell.mk .bf16 (Ext.fin tiny))
    (value : ∀ k, mem "v" k = Cell.mk .bf16 (Ext.fin 16384))
    (acc : Values Ext .bf16 [n+1,width])
    (ha : acc (Fin.last n,(0 : Fin width),PUnit.unit) = Ext.fin ((min m 256 : ℕ) : ℝ)) :
    nextAccumulator bundle (n+1) mem key acc (Fin.last n,(0 : Fin width),PUnit.unit) =
      Ext.fin ((min (m+1) 256 : ℕ) : ℝ) := by
  show back.cast none .bf16 .bf16 (back.binary p32 .bf16 .add (acc (Fin.last n,(0 : Fin width),PUnit.unit))
    (back.binary p32 .bf16 .mul ((mem "probabilities" ((Fin.last n).val*(n+1)+key)).read .bf16)
      ((mem "v" (key*width+(0 : Fin width).val)).read .bf16))) = _
  rw [ha, Fin.val_last, prob, value]
  simp only [Cell.read, ↓reduceDIte]
  rw [back_mul16s, show tiny * 16384 = 1 by norm_num [tiny], one8, back_add16s]
  by_cases small : m < 256
  · rw [Nat.min_eq_left small.le, Nat.min_eq_left (by omega)]
    have e : (m : ℝ) + 1 = ((m + 1 : ℕ) : ℝ) := by push_cast; ring
    rw [e, count8 _ (by omega), back_cast16, count8 _ (by omega)]
  · rw [Nat.min_eq_right (by omega), Nat.min_eq_right (by omega)]
    have e : ((256 : ℕ) : ℝ) + 1 = 257 := by norm_num
    rw [e, near_257, back_cast16]
    exact count8 256 le_rfl

theorem fold_last (n : Nat) (mem : RegionName → Nat → Cell Ext)
    (prob : ∀ key, key < n+1 → mem "probabilities" (n*(n+1)+key) = Cell.mk .bf16 (Ext.fin tiny))
    (value : ∀ k, mem "v" k = Cell.mk .bf16 (Ext.fin 16384))
    (count key m : Nat) (limit : key + count ≤ n+1) (acc : Values Ext .bf16 [n+1,width])
    (ha : acc (Fin.last n,(0 : Fin width),PUnit.unit) = Ext.fin ((min m 256 : ℕ) : ℝ)) :
    accFrom bundle (n+1) mem count key acc (Fin.last n,(0 : Fin width),PUnit.unit) =
      Ext.fin ((min (m+count) 256 : ℕ) : ℝ) := by
  induction count generalizing key m acc with
  | zero => simpa [accFrom] using ha
  | succ count ih =>
    have step := step_last n mem key m (prob key (by omega)) value acc ha
    have h := ih (key+1) (m+1) (by omega) _ step
    rw [show m + (count + 1) = m + 1 + count by omega]
    exact h

theorem zero_acc (n : Nat) (i : TileIndex [n+1,width]) : zeroAccumulator bundle (n+1) i = Ext.fin 0 := by
  show back.cast none .real .bf16 (back.literal none .real 0) = _
  rw [back_literal_none, nearestIn_zero, back_cast16, nearestIn_zero]

theorem candidate_last (n : Nat) (hn : n + 1 = 16384) (mem : RegionName → Nat → Cell Ext)
    (probs : ∀ i : TileIndex [n+1,n+1], mem "probabilities" (i.1.val*(n+1)+i.2.1.val) =
      Cell.mk .bf16 (narrowProbabilities bundle (n+1) start.mem i))
    (frame : ∀ k, mem "v" k = start.mem "v" k) :
    accFrom bundle (n+1) mem (n+1) 0 (zeroAccumulator bundle (n+1))
      (Fin.last n,(0 : Fin width),PUnit.unit) = Ext.fin 256 := by
  have cast : ((n : ℝ) + 1) = 16384 := by exact_mod_cast hn
  have prob : ∀ key, key < n+1 → mem "probabilities" (n*(n+1)+key) = Cell.mk .bf16 (Ext.fin tiny) := by
    intro key inside
    have h := probs (Fin.last n,⟨key,inside⟩,PUnit.unit)
    simp only [Fin.val_last] at h
    rw [h]
    congr 1
    show back.cast none .real .bf16 (probabilities bundle (n+1) start.mem (Fin.last n,⟨key,inside⟩,PUnit.unit)) = _
    rw [probability_last, cast, back_cast16]
    exact tiny8
  have value : ∀ k, mem "v" k = Cell.mk .bf16 (Ext.fin 16384) := by
    intro k; rw [frame]; rfl
  have h := fold_last n mem prob value (n+1) 0 0 (by omega) (zeroAccumulator bundle (n+1))
    (by rw [zero_acc]; simp)
  rw [h, hn]
  norm_num

/-! ### Assembly -/

def spot : TileIndex [2097152] := (⟨2097024, by decide⟩, PUnit.unit)

theorem observed_ne (a b : State Ext) (hl : a.mem "out" 2097024 = Cell.mk .bf16 (Ext.fin 16384))
    (hr : b.mem "out" 2097024 = Cell.mk .bf16 (Ext.fin 256)) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 2097024) ≠ mapCell id (b.mem "out" 2097024)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  norm_num at values

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  have bq : 16384*width ≤ bounds "q" := by rw [q_bound]; decide
  have bk : 16384*width ≤ bounds "k" := by rw [k_bound]; decide
  have bv : 16384*width ≤ bounds "v" := by rw [v_bound]; decide
  have bo : 16384*width ≤ bounds "out" := by rw [out_bound]; decide
  have bp : 16384*16384 ≤ bounds "probabilities" := by rw [p_bound]
  obtain ⟨left, runL, safeL, wordL⟩ := run_original bundle (16383+1) (by decide) bounds bq bk bv bo start
  obtain ⟨right, mem, probs, frame, runR, safeR, wordR⟩ :=
    run_candidate bundle (16383+1) (by decide) bounds bq bk bv bo bp start
  have cellL : left.mem "out" 2097024 = Cell.mk .bf16 (Ext.fin 16384) :=
    (wordL (Fin.last 16383,(0 : Fin width),PUnit.unit)).trans
      (congrArg (Cell.mk .bf16) (original_last 16383 rfl))
  have cellR : right.mem "out" 2097024 = Cell.mk .bf16 (Ext.fin 256) :=
    (wordR (Fin.last 16383,(0 : Fin width),PUnit.unit)).trans
      (congrArg (Cell.mk .bf16) (candidate_last 16383 rfl mem probs frame))
  refine ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, ?_, ?_, ?_, ?_, ⟨0, by decide⟩, spot, trivial, observed_ne left right cellL cellR⟩
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
    rw [original_source]; exact safeL
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
    rw [candidate_source]; exact safeR
  · rw [runSchedule_singleton]
    show run back Kernels.original.surfaceBody start = some left
    rw [original_source]; exact runL
  · rw [runSchedule_singleton]
    show run back Kernels.candidate.surfaceBody start = some right
    rw [candidate_source]; exact runR

end
end VeriTile.Bench.BugDetection.attn_fa_bf16_accum.Rounded

