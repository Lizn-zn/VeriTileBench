import bench.support.FP.Rounded.SingleRows
import bench.bug_detection.tasks.attn_no_max_sub_fp16.Proofs.FP.ExtFullSafety
import bench.bug_detection.tasks.attn_no_max_sub_fp16.FPEquiv
import bench.support.FP.Lemmas.Numerics.Constants

/-! `attn_no_max_sub_fp16` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. The first query and key element of head 0 are `2^15`, every other
input is zero. The score of position 0 in row 0 is then `2^30 / √128`, far
beyond the fp16 range. The original subtracts the row maximum before the
exponential and stores `0`. The candidate converts the score to fp16 without
subtracting: it becomes `+∞`, its exponential and the row sum are `+∞`, the
probability is `∞ / ∞`, and a NaN is stored. -/
namespace VeriTile.Bench.BugDetection.attn_no_max_sub_fp16.Rounded
open VeriTile.Bench.Lemmas.AttentionNoMaxSub
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.BugDetection.attn_no_max_sub_fp16.SourceGraph VeriTile.Bench.Lemmas.AttentionNoMaxSub.SourceGraph
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem round16 (k : Kind) (p : Option ComputeDType) (x : ℝ) :
    N.round k p .fp16 x = N.round k none .fp16 x := by
  have f : format p .fp16 = format none .fp16 := by
    rcases p with _ | c
    · rfl
    · cases c <;> rfl
  simp [N, nearestExactSingle, exactSingle, nearest, f]

theorem tree16 (p : Option ComputeDType) {n : Nat} (term : Fin n → Ext)
    (t : FP.Equational.ReductionTree n) :
    treeSum N p .fp16 none term t = treeSum N none .fp16 none term t := by
  induction t with
  | input i => rfl
  | zero => exact round16 none p 0
  | add l r ihl ihr =>
      simp only [treeSum, ihl, ihr]
      cases (treeSum N none .fp16 none term l).add (treeSum N none .fp16 none term r) <;>
        simp [Rounding.apply, round16 none p]

theorem half_typed (p : Option ComputeDType) {shape : TileShape} (ax : Fin shape.length) (keep : Bool)
    (a : Values Ext .fp16 shape) :
    back.reduceSumTyped p .fp16 ax keep a = some (OnExt.halfSum ax keep a) := by
  show (some fun i => ofFloat .fp16 (treeSum N p .fp16 none
    (fun k => toFloat .fp16 (axisLanes shape ax keep a i k)) (plans.sums p shape ax keep i).tree)) = _
  simp only [tree16]
  rfl

theorem supported : OnExt.DotSupport back dot :=
  ⟨fun p _ _ _ a b => dot_supported p a b, fun p _ ax keep a => half_typed p ax keep a⟩

/-- The first query element and the first key element are `2^15`; the rest is zero. -/
def start : State Ext where
  mem := fun q a =>
    if q = "q" ∨ q = "k" then Cell.mk .bf16 (Ext.fin (if a = 0 then 32768 else 0))
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i)))
  · exact fun j => Ext.fin (if j.1.val = 0 then 32768 else 0)
  · exact fun j => Ext.fin (if j.1.val = 0 then 32768 else 0)
  · exact fun _ => Ext.fin 0

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 131072 else 0

theorem q_bound : bounds "q" = 131072 := by simp [bounds, IO.FP.io, IO.core]
theorem k_bound : bounds "k" = 131072 := by simp [bounds, IO.FP.io, IO.core]
theorem v_bound : bounds "v" = 131072 := by simp [bounds, IO.FP.io, IO.core]
theorem out_bound : bounds "out" = 131072 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [131072] at j
      change TileShape.linearIndex [131072] j < bounds "q"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,q_bound] using j.1.isLt
    · change TileIndex [131072] at j
      change TileShape.linearIndex [131072] j < bounds "k"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,k_bound] using j.1.isLt
    · change TileIndex [131072] at j
      change TileShape.linearIndex [131072] j < bounds "v"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,v_bound] using j.1.isLt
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
  · refine ⟨_, rfl, ?_⟩
    split_ifs <;> norm_num [standardBound]
  · refine ⟨_, rfl, ?_⟩
    split_ifs <;> norm_num [standardBound]
  · exact ⟨0, rfl, by norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  · change TileIndex [131072] at j
    show (if ("q" : RegionName) = "q" ∨ ("q" : RegionName) = "k"
        then Cell.mk .bf16 (Ext.fin (if TileShape.linearIndex [131072] j = 0 then 32768 else 0))
        else Cell.mk .bf16 (Ext.fin 0)) = Cell.mk .bf16 (Ext.fin (if j.1.val = 0 then 32768 else 0))
    rw [if_pos (Or.inl rfl)]
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]
  · change TileIndex [131072] at j
    show (if ("k" : RegionName) = "q" ∨ ("k" : RegionName) = "k"
        then Cell.mk .bf16 (Ext.fin (if TileShape.linearIndex [131072] j = 0 then 32768 else 0))
        else Cell.mk .bf16 (Ext.fin 0)) = Cell.mk .bf16 (Ext.fin (if j.1.val = 0 then 32768 else 0))
    rw [if_pos (Or.inr rfl)]
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]
  · rfl

/-! ### Values in row 0 of head 0 -/

def spike {n : Nat} (t : Fin n) : ℝ := if t.val = 0 then 32768 else 0

theorem q_row (t : Fin 128) :
    OnExt.qValues start.mem 64 128 0 ((0 : Fin 64),t,PUnit.unit) = Ext.fin (spike t) := by
  simp [OnExt.qValues, start, Cell.read, spike]
theorem k_col (j : Fin 64) (t : Fin 128) :
    OnExt.kValues start.mem 64 128 0 (t,j,PUnit.unit) = Ext.fin (if j.val = 0 then spike t else 0) := by
  have e : (j.val * 128 + t.val = 0) ↔ (j.val = 0 ∧ t.val = 0) := by omega
  by_cases hj : j.val = 0 <;> simp [OnExt.kValues, start, Cell.read, spike, e, hj]
theorem v_zero (i : TileIndex [64,128]) : OnExt.vValues start.mem 64 128 0 i = Ext.fin 0 := by
  simp [OnExt.vValues, start, Cell.read]

/-- `2^30`. -/
def big : ℝ := 32768 * 32768

theorem big24 : nearestIn f24 big = Ext.fin big :=
  near24 1 30 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [big])
theorem big8 : nearestIn f8 big = Ext.fin big :=
  near8 1 30 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [big])

theorem product (t : Fin 64) :
    OnExt.dotValues back dot supported (OnExt.qValues start.mem 64 128 0)
      (OnExt.kValues start.mem 64 128 0) ((0 : Fin 64),t,PUnit.unit) =
      Ext.fin (if t.val = 0 then big else 0) := by
  by_cases ht : t.val = 0
  · rw [if_pos ht]
    have h := dot_first (k := 127) (OnExt.qValues start.mem 64 128 0) (OnExt.kValues start.mem 64 128 0)
      (0 : Fin 64) t spike (fun u => if t.val = 0 then spike u else 0) q_row (k_col t)
      (by simp only [spike, ht, Fin.val_zero, ↓reduceIte]; exact big24)
      (by intro u; simp [spike])
    simp only [spike, ht, Fin.val_zero, ↓reduceIte] at h
    exact h
  · rw [if_neg ht]
    refine dot_zero _ _ (0 : Fin 64) t spike (fun u => if t.val = 0 then spike u else 0)
      q_row (k_col t) ?_
    intro u; simp [ht]

/-- The scale `128^(-1/2)`. -/
def c : ℝ := (128 : ℝ) ^ (-1 / 2 : ℝ)

theorem c_pos : 0 < c := Real.rpow_pos_of_pos (by norm_num) _

theorem c_ge : (1 : ℝ) / 16 ≤ c := by
  have h : (256 : ℝ) ^ (-1 / 2 : ℝ) ≤ (128 : ℝ) ^ (-1 / 2 : ℝ) :=
    Real.rpow_le_rpow_of_nonpos (by norm_num) (by norm_num) (by norm_num)
  have e : (256 : ℝ) ^ (-1 / 2 : ℝ) = 1 / 16 := by
    rw [show (256 : ℝ) = 16 ^ (2 : ℝ) by norm_num, ← Real.rpow_mul (by norm_num)]
    norm_num
  unfold c; linarith

theorem scale_value : OnExt.scale back dot supported = Ext.fin c := by
  simp only [OnExt.scale, back_literal, back_pow _ _ (show (0:ℝ) < 128 by norm_num), back_widen]
  rfl

/-- Row 0 of the scores: the huge score at position 0, `-∞` at the masked positions. -/
theorem score_row (fill : Bool) (t : Fin 64) :
    OnExt.scores back dot supported fill start.mem 64 128 0 ((0 : Fin 64),t,PUnit.unit) =
      if 0 < t.val then Ext.negInf else Ext.fin (big * c) := by
  have projected := product t
  by_cases ht : t.val = 0
  · have nt : ¬ 0 < t.val := by omega
    rw [if_pos ht] at projected
    cases fill <;>
      simp only [OnExt.scores, projected, scale_value, back_cast16, big8, back_widen, back_mul, back_negInf,
        back_literal, back_add, Fin.val_zero, if_neg nt, add_zero, Bool.false_eq_true, ↓reduceIte]
  · have pt : 0 < t.val := by omega
    rw [if_neg ht] at projected
    cases fill <;>
      simp only [OnExt.scores, projected, scale_value, back_cast16, nearestIn_zero, back_widen, back_mul,
        back_negInf, back_add_negInf, back_cast_negInf, Fin.val_zero, if_pos pt, Bool.false_eq_true,
        ↓reduceIte]

/-! ### The original stores zero -/

theorem original_probability (t : Fin 64) :
    OnExt.probabilities back dot supported Bool.false start.mem 64 128 0 ((0 : Fin 64),t,PUnit.unit) =
      Ext.fin (if t.val = 0 then 1 else 0) := by
  have maximum : back.reduceMax (some .fp32) (shape := [64,64]) 1 Bool.true
      (OnExt.scores back dot supported Bool.false start.mem 64 128 0) ((0 : Fin 64),(0 : Fin 1),PUnit.unit) =
        Ext.fin (big * c) := by
    apply max_row_le (n := 63)
    · show OnExt.scores back dot supported Bool.false start.mem 64 128 0 ((0 : Fin 64),(0 : Fin 64),PUnit.unit) = _
      rw [score_row]; simp
    · intro k
      show OnExt.scores back dot supported Bool.false start.mem 64 128 0 ((0 : Fin 64),k,PUnit.unit) = _ ∨
        ∃ y ≤ big * c, OnExt.scores back dot supported Bool.false start.mem 64 128 0 ((0 : Fin 64),k,PUnit.unit) = _
      rw [score_row]; split_ifs
      · exact Or.inl rfl
      · exact Or.inr ⟨_, le_rfl, rfl⟩
  have weight (k : Fin 64) : back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (OnExt.scores back dot supported Bool.false start.mem 64 128 0 ((0 : Fin 64),k,PUnit.unit))
      (Ext.fin (big * c))) = Ext.fin (if k.val = 0 then 1 else 0) := by
    rw [score_row]
    by_cases hk : k.val = 0
    · have nk : ¬ 0 < k.val := by omega
      rw [if_neg nk, if_pos hk, back_sub, add_neg_cancel, back_exp_zero]
    · have pk : 0 < k.val := by omega
      rw [if_pos pk, if_neg hk, back_sub_negInf, back_exp_negInf]
  have sum : back.reduceSum (some .fp32) (shape := [64,64]) 1 Bool.true
      (fun i : TileIndex [64,64] => back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
        (OnExt.scores back dot supported Bool.false start.mem 64 128 0 i)
        (back.reduceMax (some .fp32) (shape := [64,64]) 1 Bool.true
          (OnExt.scores back dot supported Bool.false start.mem 64 128 0) (i.1,(0 : Fin 1),PUnit.unit))))
      ((0 : Fin 64),(0 : Fin 1),PUnit.unit) = Ext.fin (∑ k : Fin 64, if k.val = 0 then 1 else 0) := by
    apply sum_row
    intro k
    show back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (OnExt.scores back dot supported Bool.false start.mem 64 128 0 ((0 : Fin 64),k,PUnit.unit))
      (back.reduceMax (some .fp32) (shape := [64,64]) 1 Bool.true
        (OnExt.scores back dot supported Bool.false start.mem 64 128 0) ((0 : Fin 64),(0 : Fin 1),PUnit.unit))) = _
    rw [maximum, weight]
  have total : (∑ k : Fin 64, if k.val = 0 then (1:ℝ) else 0) = 1 := by
    rw [Finset.sum_eq_single (0 : Fin 64)]
    · simp
    · intro b _ hb
      have : b.val ≠ 0 := fun h => hb (Fin.ext h)
      simp [this]
    · simp
  simp only [OnExt.probabilities, Bool.false_eq_true, if_false]
  rw [sum, maximum, weight, total, back_div _ _ one_ne_zero, back_store, div_one]
  split_ifs
  · exact one8
  · exact nearestIn_zero _

theorem original_result :
    OnExt.resultValues back dot supported Bool.false start.mem 64 128 0
      (⟨0, by decide⟩,⟨0, by decide⟩,PUnit.unit) = Ext.fin 0 := by
  have product := dot_zero (OnExt.probabilities back dot supported Bool.false start.mem 64 128 0)
    (OnExt.vValues start.mem 64 128 0) (0 : Fin 64) (0 : Fin 128)
    (fun t => if t.val = 0 then 1 else 0) (fun _ => 0)
    original_probability (fun t => v_zero _) (fun t => mul_zero _)
  simp only [OnExt.resultValues, OnExt.dotValues]
  rw [show ((⟨0, by decide⟩ : Fin 64),(⟨0, by decide⟩ : Fin 128),PUnit.unit) =
    ((0 : Fin 64),(0 : Fin 128),PUnit.unit) from rfl, product, back_cast16, nearestIn_zero]

/-! ### The candidate stores a NaN -/

theorem big_overflows : nearestIn f11 (big * c) = Ext.posInf := by
  apply half_overflow
  have h := c_ge
  have e : (2 : ℝ) ^ (16 : ℤ) = 65536 := by norm_num
  rw [e]; unfold big; nlinarith

/-- Row 0 of the fp16 exponentials: `+∞` at position 0, zero elsewhere. -/
theorem half_exp_row (t : Fin 64) :
    OnExt.halfExp back (OnExt.scores back dot supported Bool.true start.mem 64 128 0)
      ((0 : Fin 64),t,PUnit.unit) = if t.val = 0 then Ext.posInf else Ext.fin 0 := by
  simp only [OnExt.halfExp]
  rw [score_row]
  by_cases ht : t.val = 0
  · have nt : ¬ 0 < t.val := by omega
    rw [if_neg nt, if_pos ht, back_half_none, big_overflows, back_widen_inf, back_exp_posInf, back_widen_inf]
  · have pt : 0 < t.val := by omega
    rw [if_pos pt, if_neg ht, back_cast_negInf, back_cast_negInf, back_exp_negInf, back_half_none,
      nearestIn_zero]

theorem half_zero : N.round none none .fp16 0 = Ext.fin 0 := by
  have h : N.round none none .fp16 0 = nearestIn f11 0 := by
    simp [N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format]
  rw [h, nearestIn_zero]

open Classical in
/-- An fp16 sum whose terms are `+∞` or zero is `+∞` as soon as one term is. -/
theorem inf_chain {n : Nat} (term : Fin n → Ext) (h : ∀ k, term k = .posInf ∨ term k = .fin 0)
    (l : List (Fin n)) :
    treeSum N none .fp16 none term (FP.Equational.ReductionTree.ofList l) =
      if ∃ k ∈ l, term k = .posInf then Ext.posInf else Ext.fin 0 := by
  induction l with
  | nil =>
      simp only [FP.Equational.ReductionTree.ofList, List.foldr_nil, treeSum, half_zero]
      simp
  | cons i rest ih =>
      have step : treeSum N none .fp16 none term (FP.Equational.ReductionTree.ofList (i :: rest)) =
          N.apply none none .fp16 ((term i).add
            (treeSum N none .fp16 none term (FP.Equational.ReductionTree.ofList rest))) := rfl
      rw [step, ih]
      by_cases tail : ∃ k ∈ rest, term k = .posInf
      · have all : ∃ k ∈ i :: rest, term k = .posInf := by
          obtain ⟨k, hk, e⟩ := tail
          exact ⟨k, List.mem_cons_of_mem _ hk, e⟩
        rw [if_pos tail, if_pos all]
        rcases h i with e | e <;> rw [e] <;> rfl
      · rw [if_neg tail]
        rcases h i with e | e
        · rw [if_pos ⟨i, List.mem_cons_self .., e⟩, e]; rfl
        · have none' : ¬ ∃ k ∈ i :: rest, term k = .posInf := by
            rintro ⟨k, hk, ek⟩
            rcases List.mem_cons.mp hk with rfl | hk
            · rw [e] at ek; cases ek
            · exact tail ⟨k, hk, ek⟩
          rw [if_neg none', e]
          show N.round none none .fp16 (0 + 0) = _
          rw [add_zero, half_zero]

theorem half_total :
    OnExt.halfSum (shape := [64,64]) 1 Bool.true
      (OnExt.halfExp back (OnExt.scores back dot supported Bool.true start.mem 64 128 0))
      ((0 : Fin 64),(0 : Fin 1),PUnit.unit) = Ext.posInf := by
  show treeSum N none .fp16 none
    (fun k : Fin 64 => OnExt.halfExp back (OnExt.scores back dot supported Bool.true start.mem 64 128 0)
      ((0 : Fin 64),k,PUnit.unit))
    (FP.Equational.ReductionTree.ofList (List.finRange 64)) = _
  have first : OnExt.halfExp back (OnExt.scores back dot supported Bool.true start.mem 64 128 0)
      ((0 : Fin 64),(0 : Fin 64),PUnit.unit) = Ext.posInf := by rw [half_exp_row]; simp
  have each : ∀ k : Fin 64,
      OnExt.halfExp back (OnExt.scores back dot supported Bool.true start.mem 64 128 0)
        ((0 : Fin 64),k,PUnit.unit) = Ext.posInf ∨
      OnExt.halfExp back (OnExt.scores back dot supported Bool.true start.mem 64 128 0)
        ((0 : Fin 64),k,PUnit.unit) = Ext.fin 0 := by
    intro k
    rw [half_exp_row]
    split_ifs
    · exact Or.inl rfl
    · exact Or.inr rfl
  rw [inf_chain _ each, if_pos ⟨(0 : Fin 64), List.mem_finRange _, first⟩]

theorem candidate_probability :
    OnExt.probabilities back dot supported Bool.true start.mem 64 128 0
      ((0 : Fin 64),(0 : Fin 64),PUnit.unit) = Ext.nan := by
  simp only [OnExt.probabilities, if_true, OnExt.halfProbabilities]
  rw [half_total, half_exp_row]
  simp only [Fin.val_zero, if_true, back_widen_inf, back_div_inf, back_cast_nan]

theorem candidate_result :
    OnExt.resultValues back dot supported Bool.true start.mem 64 128 0
      (⟨0, by decide⟩,⟨0, by decide⟩,PUnit.unit) = Ext.nan := by
  have product := dot_nan (k := 63) (OnExt.probabilities back dot supported Bool.true start.mem 64 128 0)
    (OnExt.vValues start.mem 64 128 0) (0 : Fin 64) (0 : Fin 128) candidate_probability
  simp only [OnExt.resultValues, OnExt.dotValues]
  rw [show ((⟨0, by decide⟩ : Fin 64),(⟨0, by decide⟩ : Fin 128),PUnit.unit) =
    ((0 : Fin 64),(0 : Fin 128),PUnit.unit) from rfl, product, back_cast_nan]

/-! ### Assembly -/

theorem original_source : Kernels.original = OnExt.source Bool.false 16 64 128 := by rfl
theorem candidate_source : Kernels.candidate = OnExt.source Bool.true 16 64 128 := by rfl

alias positive := VeriTile.Bench.Lemmas.Numerics.pos_64
alias depthPositive := VeriTile.Bench.Lemmas.Numerics.pos_128

def left : State Ext :=
  (OnExt.execution back dot supported Bool.false (15+1) 64 128 positive start).val
def right : State Ext :=
  (OnExt.execution back dot supported Bool.true (15+1) 64 128 positive start).val

theorem left_cell : left.mem "out" 0 = Cell.mk .bf16 (Ext.fin 0) := by
  show (OnExt.execution back dot supported Bool.false (15+1) 64 128 positive start).val.mem "out" 0 = _
  rw [OnExt.execution_zero back dot supported Bool.false 15 64 128 positive depthPositive start]
  exact congrArg (Cell.mk .bf16) original_result

theorem right_cell : right.mem "out" 0 = Cell.mk .bf16 Ext.nan := by
  show (OnExt.execution back dot supported Bool.true (15+1) 64 128 positive start).val.mem "out" 0 = _
  rw [OnExt.execution_zero back dot supported Bool.true 15 64 128 positive depthPositive start]
  exact congrArg (Cell.mk .bf16) candidate_result

theorem safe_side (fill : Bool) :
    Safety.traceSafeList back bounds (OnExt.source fill 16 64 128).surfaceBody start :=
  OnExt.source_safe back dot supported fill bounds (by rw [q_bound]) (by rw [k_bound])
    (by rw [v_bound]) (by rw [out_bound]) start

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
  exact (OnExt.execution back dot supported Bool.false (15+1) 64 128 positive start).property

theorem run_right : runSchedule [job Kernels.candidate N plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]
  exact (OnExt.execution back dot supported Bool.true (15+1) 64 128 positive start).property

def spot : TileIndex [131072] := (⟨0, by decide⟩, PUnit.unit)

theorem observed_ne (a b : State Ext) (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin 0))
    (hr : b.mem "out" 0 = Cell.mk .bf16 Ext.nan) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  cases values

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, spot, trivial, observed_ne left right left_cell right_cell⟩

end
end VeriTile.Bench.BugDetection.attn_no_max_sub_fp16.Rounded
