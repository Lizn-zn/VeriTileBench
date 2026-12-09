import bench.bug_detection.tasks.ben_ce_vocab_parallel.Proofs.FP.ExtExecution
import bench.bug_detection.tasks.ben_ce_vocab_parallel.Proofs.FP.RoundedCerts
import bench.bug_detection.tasks.ben_ce_vocab_parallel.FPEquiv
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
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.RMSDivision.ExtExecution
import bench.support.FP.Lemmas.RMSDivision.Rounded
import bench.support.FP.Lemmas.RMSDivision.Source
import bench.support.FP.Lemmas.LogDomainSoftmax.ExtExecution
import bench.support.FP.Lemmas.LogDomainSoftmax.Rounded
import bench.support.FP.Lemmas.LogDomainSoftmax.RoundedCerts
import bench.support.FP.Lemmas.LogDomainSoftmax.Source
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.RMSNorm.Model

/-! `ben_ce_vocab_parallel` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Every row of `x` holds `0` in column 0, `w = -197/32` in columns
1–323 and 512–850, and `-200` elsewhere; every target is column 0.

The loss of a row is its log-sum-exp, since the target logit is `0`. Columns
holding `w` exponentiate to `E = 9106143 · 2^-32` (the fp32 rounding of
`2^(w·c)`, with `c` the fp32 constant `log2 e`), and columns holding `-200` to
`0`.

* The original takes one logarithm of `1 + 662·E`. It rounds to exactly
  `449/512`, the bf16 midpoint between `7/8` and `225/256`, and is stored as
  the even neighbour `7/8`.
* The candidate joins the two halves of the vocabulary. The first half gives
  `La = log(1 + 323·E)`, the second `w + log 339`, and the join adds
  `log(1 + Z)` with `Z` the fp32 rounding of `2^((w + log 339 - La)·c)`. Each
  logarithm is rounded to fp32, and the total lies just above `449/512`, so
  `225/256` is stored. -/
namespace VeriTile.Bench.BugDetection.ben_ce_vocab_parallel.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.VocabParallel (source)
open VeriTile.Triton.FP.VocabParallel.Rounded (execution output_cell safe result lse join maxAt sumAt expAt
  matrix load32 target)
open VeriTile.Bench.BugDetection.ben_ce_vocab_parallel.Certs
open VeriTile.Bench.Lemmas.RMSDivision.Rounded (round_at)
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (tiny_zero back_exp_fin roundP_at)
open VeriTile.Bench.Lemmas.LogDomainSoftmax.Rounded (back_log)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000

/-! ### Scalar facts -/

abbrev w : ℝ := -197 / 32
abbrev Ev : ℝ := 9106143 * 2 ^ (-32 : ℤ)
abbrev La : ℝ := 8751992 * 2 ^ (-24 : ℤ)
abbrev Lnb : ℝ := 12218008 * 2 ^ (-21 : ℤ)
abbrev Zv : ℝ := 14314311 * 2 ^ (-25 : ℤ)
abbrev Lj : ℝ := 11921681 * 2 ^ (-25 : ℤ)
abbrev Lo : ℝ := 14712832 * 2 ^ (-24 : ℤ)

theorem E_value : nearestIn f24 ((2 : ℝ) ^ ((w + -0) * 1.4426950408889634)) = .fin Ev := by
  have e : ((w + -0) * 1.4426950408889634 : ℝ) = ((-1421054615275628949/160000000000000000 : ℝ)) := by norm_num
  rw [e]
  have b := E_bounds
  rw [round_at f24 (by norm_num) (by norm_num [Format.jmin]) (-9) (by norm_num) (by norm_num) 9106143 _
    (le_trans (by norm_num) b.1.le) (lt_trans b.2 (by norm_num))
    (lt_of_le_of_lt (by norm_num) b.1) (lt_of_lt_of_le b.2 (by norm_num))]
  norm_num

theorem La_value : nearestIn f24 (Real.log (1 + 323 * Ev)) = .fin La := by
  have e : (1 + 323 * Ev : ℝ) = (7236251485/4294967296 : ℝ) := by norm_num
  rw [e]
  have b := La_bounds
  rw [round_at f24 (by norm_num) (by norm_num [Format.jmin]) (-1) (by norm_num) (by norm_num) 8751992 _
    (le_trans (by norm_num) b.1.le) (lt_trans b.2 (by norm_num))
    (lt_of_le_of_lt (by norm_num) b.1) (lt_of_lt_of_le b.2 (by norm_num))]
  norm_num

theorem Lnb_value : nearestIn f24 (Real.log 339) = .fin Lnb := by
  have b := Lnb_bounds
  rw [round_at f24 (by norm_num) (by norm_num [Format.jmin]) 2 (by norm_num) (by norm_num) 12218008 _
    (le_trans (by norm_num) b.1.le) (lt_trans b.2 (by norm_num))
    (lt_of_le_of_lt (by norm_num) b.1) (lt_of_lt_of_le b.2 (by norm_num))]
  norm_num

theorem Z_value : nearestIn f24 ((2 : ℝ) ^ ((w + Lnb + -(0 + La)) * 1.4426950408889634)) = .fin Zv := by
  have e : ((w + Lnb + -(0 + La)) * 1.4426950408889634 : ℝ) =
      ((-12887472171182634490311/10485760000000000000000 : ℝ)) := by norm_num
  rw [e]
  have b := Z_bounds
  rw [round_at f24 (by norm_num) (by norm_num [Format.jmin]) (-2) (by norm_num) (by norm_num) 14314311 _
    (le_trans (by norm_num) b.1.le) (lt_trans b.2 (by norm_num))
    (lt_of_le_of_lt (by norm_num) b.1) (lt_of_lt_of_le b.2 (by norm_num))]
  norm_num

theorem Lj_value : nearestIn f24 (Real.log (1 + Zv)) = .fin Lj := by
  have e : (1 + Zv : ℝ) = (47868743/33554432 : ℝ) := by norm_num
  rw [e]
  have b := Lj_bounds
  rw [round_at f24 (by norm_num) (by norm_num [Format.jmin]) (-2) (by norm_num) (by norm_num) 11921681 _
    (le_trans (by norm_num) b.1.le) (lt_trans b.2 (by norm_num))
    (lt_of_le_of_lt (by norm_num) b.1) (lt_of_lt_of_le b.2 (by norm_num))]
  norm_num

theorem Lo_value : nearestIn f24 (Real.log (1 + 662 * Ev)) = .fin Lo := by
  have e : (1 + 662 * Ev : ℝ) = (5161616981/2147483648 : ℝ) := by norm_num
  rw [e]
  have b := Lo_bounds
  rw [round_at f24 (by norm_num) (by norm_num [Format.jmin]) (-1) (by norm_num) (by norm_num) 14712832 _
    (le_trans (by norm_num) b.1.le) (lt_trans b.2 (by norm_num))
    (lt_of_le_of_lt (by norm_num) b.1) (lt_of_lt_of_le b.2 (by norm_num))]
  norm_num

theorem tiny_value (x : ℝ) (h : x ≤ -150) : nearestIn f24 ((2 : ℝ) ^ (x * 1.4426950408889634)) = .fin 0 := by
  apply tiny_zero (Real.rpow_pos_of_pos (by norm_num) _)
  rw [← Real.rpow_intCast]
  exact Real.rpow_le_rpow_of_exponent_le (by norm_num) (by push_cast; nlinarith)

/-- The original's loss `449/512` is a bf16 tie, stored as the even `7/8`. -/
theorem original_round : nearestIn f8 (Lo + -0) = .fin (7 / 8) := by
  rw [nearestIn_mid f8 _ (by rw [abs_of_pos (by norm_num)]; norm_num)
    (by rw [abs_of_pos (by norm_num)]; norm_num) (by norm_num) (by norm_num [Format.jmin])]
  have r := roundP_at (p := 8) (-1) (x := Lo + -0) (by norm_num) (by norm_num) 224
    (rne_unique _ _ (Or.inr ⟨by norm_num [abs_eq], by decide⟩))
  show Ext.fin (roundP 8 _) = _
  rw [r]; norm_num

theorem candidate_round : nearestIn f8 (0 + La + Lj + -0) = .fin (225 / 256) := by
  rw [round_at f8 (by norm_num) (by norm_num [Format.jmin]) (-1) (by norm_num) (by norm_num) 225 _
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
  norm_num

theorem back_max_fin (a b : ℝ) (h : b < a) :
    back.binary (some .fp32) .real .max (.fin a) (.fin b) = .fin a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, binaryExact, Ext.maxNum, Ext.lt,
    not_lt.mpr h.le, N, nearestExactSingle, exactSingle, arith]

/-! ### Row reductions without kept axis -/

theorem max_first {rows n : Nat} (xs : Values Ext .real [rows,n+1]) (r : Fin rows) (a : ℝ)
    (h0 : xs (r, (0 : Fin (n+1)), PUnit.unit) = .fin a)
    (h : ∀ k : Fin (n+1), ∃ y ≤ a, xs (r, k, PUnit.unit) = .fin y) :
    back.reduceMax (some .fp32) (shape := [rows,n+1]) 1 Bool.false xs (r, PUnit.unit) = .fin a := by
  show pickFold Ext.maxNum .negInf ((List.finRange (n+1)).map
    (axisLanes [rows,n+1] 1 Bool.false xs (r, PUnit.unit))) = _
  rw [List.finRange_succ]
  show List.foldl Ext.maxNum (xs (r, (0 : Fin (n+1)), PUnit.unit)) _ = _
  rw [h0]
  apply Exact.foldl_max_le
  intro x hx
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hx
  right
  obtain ⟨y, hy, e⟩ := h ⟨k.val, k.isLt⟩
  exact ⟨y, hy, e⟩

theorem sum_row_false {rows width : Nat} (xs : Values Ext .real [rows,width]) (r : Fin rows)
    (f : Fin width → ℝ) (h : ∀ k, xs (r, k, PUnit.unit) = .fin (f k)) :
    back.reduceSum (some .fp32) (shape := [rows,width]) 1 Bool.false xs (r, PUnit.unit) = .fin (∑ k, f k) := by
  show FP.ScalarReduction.value (algebraOf N plans) _ _ _ = _
  refine (tree_value (FP.ScalarReduction.inputs [rows,width] 1 Bool.false xs (r, PUnit.unit)) f h _).trans ?_
  exact congrArg Ext.fin (Exact.plan_sum f _)

/-! ### The witness -/

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

/-- The logit in column `j` of every row. -/
def xWord (j : Nat) : ℝ :=
  if j = 0 then 0 else if j ≤ 323 then w else if j < 512 then -200 else if j < 851 then w else -200

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))
  · exact fun j => Ext.fin (xWord (j.1.val % 1024))
  · exact fun _ => (0 : Nat)

def init : State Ext where
  mem := fun q a =>
    if q = "x" then Cell.mk .bf16 (Ext.fin (xWord (a % 1024)))
    else if q = "target" then Cell.mk .nat 0
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

theorem admissible_vals : IO.FP.admissible vals := by
  intro r
  change (0 : Nat) < 1024
  decide

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 65536 else 0

theorem bound (q : RegionName) (h : q ∈ (IO.FP.io Ext).buffers) : bounds q = 65536 := by
  simp [bounds, h]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [64*1024] at j
      change TileShape.linearIndex [64*1024] j < bounds "x"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "x" (by simp [IO.FP.io, IO.core])] using j.1.isLt
    · change TileIndex [64] at j
      change TileShape.linearIndex [64] j < bounds "target"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
        bound "target" (by simp [IO.FP.io, IO.core])] using j.1.isLt.trans (by decide : (64:Nat) < 65536)
  · intro o j _
    fin_cases o
    change TileIndex [64] at j
    change TileShape.linearIndex [64] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,
      bound "out" (by simp [IO.FP.io, IO.core])] using j.1.isLt.trans (by decide : (64:Nat) < 65536)
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · refine ⟨_, rfl, ?_⟩
    unfold xWord; split_ifs <;> norm_num [standardBound]
  · exact trivial

theorem input_cells : (IO.FP.io Ext).InputCells vals init := by
  intro i j _
  fin_cases i
  · change TileIndex [64*1024] at j
    change init.mem "x" (TileShape.linearIndex [64*1024] j) = Cell.mk .bf16 (Ext.fin (xWord (j.1.val % 1024)))
    simp [init, TileShape.linearIndex, TileShape.product]
  · change TileIndex [64] at j
    change init.mem "target" (TileShape.linearIndex [64] j) = Cell.mk .nat 0
    simp [init]

/-! ### Row 0 -/

abbrev row0 : Fin 64 := ⟨0, by decide⟩

theorem target_zero (r : Nat) : target init r = 0 := by
  simp [target, init, Cell.read]

theorem lane (part st : Nat) (k : Fin part) (hk : st + k.val < 1024) :
    matrix back 64 (512+512) part st init (row0, k, PUnit.unit) = Ext.fin (xWord (st + k.val)) := by
  show back.cast (some .fp32) .bf16 .real (Cell.read .bf16 (init.mem "x" (0 * (512+512) + st + k.val))) = _
  have m : (0 * (512+512) + st + k.val) % 1024 = st + k.val := by omega
  show back.cast (some .fp32) .bf16 .real (Cell.read .bf16
    (Cell.mk .bf16 (Ext.fin (xWord ((0 * (512+512) + st + k.val) % 1024))))) = _
  simp only [Cell.read, dite_true, m]
  exact back_widen _ _

theorem xWord_le_zero (j : Nat) : xWord j ≤ 0 := by unfold xWord; split_ifs <;> norm_num

theorem max_full : maxAt back 64 (512+512) (512+512) 0 init (row0, PUnit.unit) = .fin 0 := by
  apply max_first (n := 1023) _ row0 0
  · rw [lane _ _ _ (by decide)]; simp [xWord]
  · intro k
    exact ⟨_, xWord_le_zero _, lane _ _ k (by have := k.isLt; omega)⟩

theorem max_a : maxAt back 64 (512+512) 512 0 init (row0, PUnit.unit) = .fin 0 := by
  apply max_first (n := 511) _ row0 0
  · rw [lane _ _ _ (by decide)]; simp [xWord]
  · intro k
    exact ⟨_, xWord_le_zero _, lane _ _ k (by have := k.isLt; omega)⟩

theorem max_b : maxAt back 64 (512+512) 512 512 init (row0, PUnit.unit) = .fin w := by
  apply max_first (n := 511) _ row0 w
  · rw [lane _ _ _ (by decide)]; simp [xWord]
  · intro k
    refine ⟨_, ?_, lane _ _ k (by have := k.isLt; omega)⟩
    have := k.isLt
    unfold xWord; split_ifs <;> first | omega | norm_num

/-- Exponentials of the centered full row and first half. -/
def eWord (j : Nat) : ℝ := if j = 0 then 1 else if j ≤ 323 ∨ (512 ≤ j ∧ j < 851) then Ev else 0

theorem exp_centered (part st : Nat) (hmax : maxAt back 64 (512+512) part st init (row0, PUnit.unit) = .fin 0)
    (k : Fin part) (hk : st + k.val < 1024) :
    expAt back 64 (512+512) part st init (row0, k, PUnit.unit) = Ext.fin (eWord (st + k.val)) := by
  show back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
    (matrix back 64 (512+512) part st init (row0, k, PUnit.unit))
    (maxAt back 64 (512+512) part st init (row0, PUnit.unit))) = _
  rw [lane _ _ _ hk, hmax, back_sub, back_exp_fin]
  unfold xWord eWord
  split_ifs <;> first | omega | exact E_value | exact tiny_value _ (by norm_num) | (simp only [sub_self, sub_zero, neg_zero, add_zero, zero_mul, Real.rpow_zero]; exact one24)

theorem split_sum {n : Nat} (g : Fin n → ℝ) (p q : Fin n → Prop) [DecidablePred p] [DecidablePred q]
    (a b : ℝ) (hg : ∀ k, g k = (if p k then a else 0) + (if q k then b else 0)) :
    ∑ k, g k = (Finset.univ.filter p).card * a + (Finset.univ.filter q).card * b := by
  simp only [hg, Finset.sum_add_distrib, Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const,
    nsmul_eq_mul]

theorem sum_full : sumAt back 64 (512+512) (512+512) 0 init (row0, PUnit.unit) = .fin (1 + 662 * Ev) := by
  refine (sum_row_false _ row0 (fun k : Fin (512+512) => eWord (0 + k.val))
    (fun k => exp_centered _ _ max_full k (by have := k.isLt; omega))).trans ?_
  congr 1
  rw [split_sum _ (fun k : Fin (512+512) => k.val = 0)
    (fun k : Fin (512+512) => k.val ≠ 0 ∧ (k.val ≤ 323 ∨ (512 ≤ k.val ∧ k.val < 851))) 1 Ev
    (by intro k; unfold eWord; simp only [zero_add]; split_ifs <;> first | omega | simp_all)]
  have c1 : (Finset.univ.filter (fun k : Fin (512+512) => k.val = 0)).card = 1 := by decide
  have c2 : (Finset.univ.filter (fun k : Fin (512+512) =>
      k.val ≠ 0 ∧ (k.val ≤ 323 ∨ (512 ≤ k.val ∧ k.val < 851)))).card = 662 := by decide
  rw [c1, c2]; norm_num

theorem sum_a : sumAt back 64 (512+512) 512 0 init (row0, PUnit.unit) = .fin (1 + 323 * Ev) := by
  refine (sum_row_false _ row0 (fun k : Fin 512 => eWord (0 + k.val))
    (fun k => exp_centered _ _ max_a k (by have := k.isLt; omega))).trans ?_
  congr 1
  rw [split_sum _ (fun k : Fin 512 => k.val = 0) (fun k : Fin 512 => k.val ≠ 0 ∧ k.val ≤ 323) 1 Ev
    (by intro k; have := k.isLt; unfold eWord; simp only [zero_add]; split_ifs <;> first | omega | simp_all)]
  have c1 : (Finset.univ.filter (fun k : Fin 512 => k.val = 0)).card = 1 := by decide
  have c2 : (Finset.univ.filter (fun k : Fin 512 => k.val ≠ 0 ∧ k.val ≤ 323)).card = 323 := by decide
  rw [c1, c2]; norm_num

theorem exp_b (k : Fin 512) :
    expAt back 64 (512+512) 512 512 init (row0, k, PUnit.unit) = Ext.fin (if k.val < 339 then 1 else 0) := by
  show back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
    (matrix back 64 (512+512) 512 512 init (row0, k, PUnit.unit))
    (maxAt back 64 (512+512) 512 512 init (row0, PUnit.unit))) = _
  have := k.isLt
  rw [lane _ _ _ (by omega), max_b, back_sub, back_exp_fin]
  unfold xWord
  split_ifs <;> first | omega | exact tiny_value _ (by norm_num [w]) | (simp only [add_neg_cancel, zero_mul, Real.rpow_zero]; exact one24)

theorem sum_b : sumAt back 64 (512+512) 512 512 init (row0, PUnit.unit) = .fin 339 := by
  refine (sum_row_false _ row0 (fun k : Fin 512 => if k.val < 339 then 1 else 0) exp_b).trans ?_
  congr 1
  rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
  have c : (Finset.univ.filter (fun k : Fin 512 => k.val < 339)).card = 339 := by decide
  rw [c]; norm_num

theorem lse_full : lse back 64 (512+512) (512+512) 0 init (row0, PUnit.unit) = .fin (0 + Lo) := by
  show back.binary (some .fp32) .real .add (maxAt back 64 (512+512) (512+512) 0 init (row0, PUnit.unit))
    (back.unary (some .fp32) .log (sumAt back 64 (512+512) (512+512) 0 init (row0, PUnit.unit))) = _
  rw [max_full, sum_full, back_log, if_neg (by norm_num), if_neg (by norm_num), Lo_value, back_add]

theorem lse_a : lse back 64 (512+512) 512 0 init (row0, PUnit.unit) = .fin (0 + La) := by
  show back.binary (some .fp32) .real .add (maxAt back 64 (512+512) 512 0 init (row0, PUnit.unit))
    (back.unary (some .fp32) .log (sumAt back 64 (512+512) 512 0 init (row0, PUnit.unit))) = _
  rw [max_a, sum_a, back_log, if_neg (by norm_num), if_neg (by norm_num), La_value, back_add]

theorem lse_b : lse back 64 (512+512) 512 512 init (row0, PUnit.unit) = .fin (w + Lnb) := by
  show back.binary (some .fp32) .real .add (maxAt back 64 (512+512) 512 512 init (row0, PUnit.unit))
    (back.unary (some .fp32) .log (sumAt back 64 (512+512) 512 512 init (row0, PUnit.unit))) = _
  rw [max_b, sum_b, back_log, if_neg (by norm_num), if_neg (by norm_num), Lnb_value, back_add]

theorem joined : join back (.fin (0 + La)) (.fin (w + Lnb)) = .fin (0 + La + Lj) := by
  show back.binary (some .fp32) .real .add (back.binary (some .fp32) .real .max (.fin (0 + La)) (.fin (w + Lnb)))
    (back.unary (some .fp32) .log (back.binary (some .fp32) .real .add
      (back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub (.fin (0 + La))
        (back.binary (some .fp32) .real .max (.fin (0 + La)) (.fin (w + Lnb)))))
      (back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub (.fin (w + Lnb))
        (back.binary (some .fp32) .real .max (.fin (0 + La)) (.fin (w + Lnb))))))) = _
  rw [back_max_fin _ _ (by norm_num), back_sub, back_sub, add_neg_cancel, back_exp_zero, back_exp_fin, Z_value,
    back_add, back_log, if_neg (by norm_num), if_neg (by norm_num), Lj_value, back_add]

theorem target_load : load32 back init (row0.val * (512+512) + target init row0.val) = .fin 0 := by
  rw [target_zero]
  show back.cast (some .fp32) .bf16 .real (Cell.read .bf16 (init.mem "x" (0 * (512+512) + 0))) = _
  simp only [init, if_true, Cell.read, dite_true]
  rw [show xWord ((0 * (512+512) + 0) % 1024) = 0 by simp [xWord]]
  exact back_widen _ _

theorem result_value (candidate : Bool) :
    result back candidate 64 512 init (row0, PUnit.unit) =
      Ext.fin (if candidate then 225 / 256 else 7 / 8) := by
  cases candidate
  · show back.cast none .real .bf16 (back.binary (some .fp32) .real .sub
      (lse back 64 (512+512) (512+512) 0 init (row0, PUnit.unit))
      (load32 back init (row0.val * (512+512) + target init row0.val))) = _
    rw [lse_full, target_load, back_sub, back_store, zero_add]
    exact original_round
  · show back.cast none .real .bf16 (back.binary (some .fp32) .real .sub
      (join back (lse back 64 (512+512) 512 0 init (row0, PUnit.unit))
        (lse back 64 (512+512) 512 512 init (row0, PUnit.unit)))
      (load32 back init (row0.val * (512+512) + target init row0.val))) = _
    rw [lse_a, lse_b, joined, target_load, back_sub, back_store]
    exact candidate_round

/-! ### Assembly -/

theorem original_source : Kernels.original = source Bool.false 64 512 := by rfl
theorem candidate_source : Kernels.candidate = source Bool.true 64 512 := by rfl

theorem cell (candidate : Bool) :
    (execution back candidate 64 512 init (by decide)).val.mem "out" 0 =
      Cell.mk .bf16 (Ext.fin (if candidate then 225 / 256 else 7 / 8)) := by
  rw [output_cell back candidate 64 512 init (by decide) row0, result_value]

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin (7 / 8)))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin (225 / 256))) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  norm_num at values

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  have bx : 64 * (512+512) ≤ bounds "x" := by rw [bound "x" (by simp [IO.FP.io, IO.core])]
  have bt : 64 ≤ bounds "target" := by rw [bound "target" (by simp [IO.FP.io, IO.core])]; decide
  have bo : 64 ≤ bounds "out" := by rw [bound "out" (by simp [IO.FP.io, IO.core])]; decide
  have valid : ∀ r : Fin 64, target init r.val < 512+512 := fun r => by rw [target_zero]; decide
  refine ⟨N, nearestExactSingle_admitsTable, plans, vals, admissible_vals, standard_inputs, bounds, init,
    (execution back Bool.false 64 512 init (by decide)).val, (execution back Bool.true 64 512 init (by decide)).val,
    in_bounds, input_cells, ?_, ?_, ?_, ?_, ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne _ _ (cell Bool.false) (cell Bool.true)⟩
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.original.surfaceBody init
    rw [original_source]
    exact safe back Bool.false 64 512 init (by decide) bounds bx bt bo valid
  · rw [scheduleSafe_singleton]
    show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody init
    rw [candidate_source]
    exact safe back Bool.true 64 512 init (by decide) bounds bx bt bo valid
  · rw [runSchedule_singleton]
    show run back Kernels.original.surfaceBody init = some _
    rw [original_source]
    exact (execution back Bool.false 64 512 init (by decide)).property
  · rw [runSchedule_singleton]
    show run back Kernels.candidate.surfaceBody init = some _
    rw [candidate_source]
    exact (execution back Bool.true 64 512 init (by decide)).property

#axiomsClean inequivalent
end
end VeriTile.Bench.BugDetection.ben_ce_vocab_parallel.Rounded
