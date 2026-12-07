import bench.support.FP.Rounded.Exact
import bench.bug_detection.tasks.attn_softcap_missing.Proofs.FP.ExtFullSafety
import bench.bug_detection.tasks.attn_softcap_missing.Proofs.FP.ExtFirstRow
import bench.bug_detection.tasks.attn_softcap_missing.FPEquiv
import bench.support.FP.Lemmas.Numerics.Constants

/-! `attn_softcap_missing` is inequivalent under the rule table. The
counterexample runs in the backend that never rounds. Query row 1 and key
column 0 have inner product `2^30`, every other inner product is `0`, and the
value rows are the indicator of position 0. In row 1 the visible scores are
`τ` and `0`, so the stored weight of position 0 is `1 / (1 + 2^(-τ·c))`. The
original caps the score, `τ = 50·tanh(x/50) < 50`, while the candidate uses
the uncapped `τ = x > 50`. -/
namespace VeriTile.Bench.BugDetection.attn_softcap_missing.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact
open VeriTile.Bench.BugDetection.attn_softcap_missing.SourceGraph
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem supported : OnExt.DotSupport back dot := fun p _ _ _ a b => dot_supported p a b

/-- Queries and keys are zero; value row 0 of head 0 is one, the rest zero. -/
def start : State Ext where
  mem := fun q a =>
    if q = "v" then Cell.mk .bf16 (Ext.fin (if a < 128 then 1 else 0))
    else if q = "q" then Cell.mk .bf16 (Ext.fin (if a = 128 then 32768 else 0))
    else if q = "k" then Cell.mk .bf16 (Ext.fin (if a = 0 then 32768 else 0))
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i)))
  · exact fun j => Ext.fin (if j.1.val = 128 then 32768 else 0)
  · exact fun j => Ext.fin (if j.1.val = 0 then 32768 else 0)
  · exact fun j => Ext.fin (if j.1.val < 128 then 1 else 0)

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
  · refine ⟨_, rfl, ?_⟩
    split_ifs <;> norm_num [standardBound]

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  · change TileIndex [131072] at j
    show Cell.mk .bf16 (Ext.fin (if TileShape.linearIndex [131072] j = 128 then 32768 else 0)) =
      Cell.mk .bf16 (Ext.fin (if j.1.val = 128 then 32768 else 0))
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]
  · change TileIndex [131072] at j
    show Cell.mk .bf16 (Ext.fin (if TileShape.linearIndex [131072] j = 0 then 32768 else 0)) =
      Cell.mk .bf16 (Ext.fin (if j.1.val = 0 then 32768 else 0))
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]
  · change TileIndex [131072] at j
    show (if ("v" : RegionName) = "v"
        then Cell.mk .bf16 (Ext.fin (if TileShape.linearIndex [131072] j < 128 then 1 else 0))
        else Cell.mk .bf16 (Ext.fin 0)) = Cell.mk .bf16 (Ext.fin (if j.1.val < 128 then 1 else 0))
    rw [if_pos rfl]
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]

/-! ### Values in row 1 of head 0 -/

def row : Fin 64 := ⟨1, by decide⟩

theorem q_row (k : Fin 128) :
    OnExt.qValues start.mem 64 128 0 (row,k,PUnit.unit) = Ext.fin (if k = 0 then 32768 else 0) := by
  have e : ((0 * 64 + 1) * 128 + k.val = 128) ↔ k = 0 := by
    constructor
    · intro h; exact Fin.ext (by simp; omega)
    · rintro rfl; simp
  simp [OnExt.qValues, start, Cell.read, row, e]

theorem k_col (t : Fin 64) (k : Fin 128) :
    OnExt.kValues start.mem 64 128 0 (k,t,PUnit.unit) = Ext.fin (if t = 0 ∧ k = 0 then 32768 else 0) := by
  have e : ((0 * 64 + t.val) * 128 + k.val = 0) ↔ (t = 0 ∧ k = 0) := by
    constructor
    · intro h; exact ⟨Fin.ext (by simp; omega), Fin.ext (by simp; omega)⟩
    · rintro ⟨rfl, rfl⟩; simp
  simp [OnExt.kValues, start, Cell.read, e]

theorem v_first (t : Fin 64) :
    OnExt.vValues start.mem 64 128 0 (t,(0 : Fin 128),PUnit.unit) =
      Ext.fin (if t = 0 then 1 else 0) := by
  have e : (t.val * 128 < 128) ↔ t = 0 := by
    constructor
    · intro h; exact Fin.ext (by simp; omega)
    · rintro rfl; simp
  simp [OnExt.vValues, start, Cell.read, e]

/-- The scaled score of position 0 in row 1 before capping. -/
def raw : ℝ := 32768 * 32768 * (128:ℝ) ^ (-1/2 : ℝ)

theorem raw_big : 50 < raw := by
  have h256 : (256:ℝ) ^ (-1/2 : ℝ) = 1 / 16 := by
    rw [show (256:ℝ) = (16:ℝ) ^ (2:ℝ) by norm_num, ← Real.rpow_mul (by norm_num)]
    norm_num [Real.rpow_neg_one]
  have le : (256:ℝ) ^ (-1/2 : ℝ) ≤ (128:ℝ) ^ (-1/2 : ℝ) :=
    Real.rpow_le_rpow_of_exponent_nonpos (by norm_num) (by norm_num) (by norm_num)
  rw [h256] at le
  unfold raw
  nlinarith

/-- The score of position 0 in row 1: capped in the original, raw in the candidate. -/
def sigma (b : Bool) : ℝ := if b then raw else 50 * Real.tanh (raw / 50)

theorem sigma_pos (b : Bool) : 0 < sigma b := by
  have r := raw_big
  cases b
  · have pos : 0 < raw / 50 := by positivity
    have t : 0 < Real.tanh (raw / 50) := by
      rw [Real.tanh_eq_sinh_div_cosh]
      exact div_pos (Real.sinh_pos_iff.mpr pos) (Real.cosh_pos _)
    simp only [sigma, Bool.false_eq_true, if_false]; positivity
  · simp only [sigma, if_true]; linarith

theorem scale_eq : OnExt.scale back dot supported = Ext.fin ((128:ℝ) ^ (-1/2 : ℝ)) := by
  have base : (0:ℝ) < 128 := by norm_num
  simp only [OnExt.scale, back_literal, back_pow _ _ _ _ base, back_cast]

/-- Row 1 of the scores: `sigma` at position 0, `0` at position 1, `-∞` beyond. -/
theorem score_row (b : Bool) (t : Fin 64) :
    OnExt.scores back dot supported b start.mem 64 128 0 (row,t,PUnit.unit) =
      if 1 < t.val then Ext.negInf else Ext.fin (if t = 0 then sigma b else 0) := by
  have projected : OnExt.dotValues back dot supported (OnExt.qValues start.mem 64 128 0)
      (OnExt.kValues start.mem 64 128 0) (row,t,PUnit.unit) =
        Ext.fin (∑ k : Fin 128, (if k = 0 then (32768:ℝ) else 0) * (if t = 0 ∧ k = 0 then 32768 else 0)) :=
    dot_fin _ _ _ _ _ _ q_row (k_col t)
  have inner : (∑ k : Fin 128, (if k = 0 then (32768:ℝ) else 0) * (if t = 0 ∧ k = 0 then 32768 else 0)) =
      if t = 0 then 32768 * 32768 else 0 := by
    by_cases ht : t = 0 <;> simp [ht]
  have fifty : (50:ℝ) ≠ 0 := by norm_num
  cases b
  · simp only [OnExt.scores, projected, inner, scale_eq, back_literal, back_cast, back_mul, back_negInf,
      Bool.false_eq_true, if_false, back_div _ _ _ _ fifty, back_tanh]
    by_cases hb : 1 < t.val
    · rw [if_pos hb, if_pos (show row.val < t.val from hb), back_add_negInf, back_cast_negInf]
    · rw [if_neg hb, if_neg (show ¬ row.val < t.val from hb), back_add, back_cast]
      by_cases ht : t = 0 <;> simp [ht, sigma, raw]
  · simp only [OnExt.scores, projected, inner, scale_eq, back_literal, back_cast, back_mul, back_negInf,
      if_true]
    by_cases hb : 1 < t.val
    · rw [if_pos hb, if_pos (show row.val < t.val from hb), back_add_negInf, back_cast_negInf]
    · rw [if_neg hb, if_neg (show ¬ row.val < t.val from hb), back_add, back_cast]
      by_cases ht : t = 0 <;> simp [ht, sigma, raw]

/-- The unnormalised attention weight of each position in row 1. -/
def weight (b : Bool) (t : Fin 64) : ℝ :=
  if 1 < t.val then 0
  else (2 : ℝ) ^ (((if t = 0 then sigma b else 0) + -sigma b) * 1.4426950408889634)

theorem total (b : Bool) :
    ∑ t, weight b t = 1 + (2 : ℝ) ^ (-sigma b * 1.4426950408889634) := by
  have rest : ∀ i : Fin 62, weight b i.succ.succ = 0 := by
    intro i; simp [weight]
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ]
  simp [rest]
  simp [weight]

theorem total_pos (b : Bool) : 0 < ∑ t, weight b t := by
  rw [total]
  have := Real.rpow_pos_of_pos (show (0:ℝ) < 2 by norm_num) (-sigma b * 1.4426950408889634)
  linarith

theorem probability_row (b : Bool) (t : Fin 64) :
    OnExt.probabilities back dot supported b start.mem 64 128 0 (row,t,PUnit.unit) =
      Ext.fin (weight b t / ∑ u, weight b u) := by
  have maximum : back.reduceMax (some .fp32) (shape := [64,64]) 1 Bool.true
      (OnExt.scores back dot supported b start.mem 64 128 0) (row,(0 : Fin 1),PUnit.unit) =
        Ext.fin (sigma b) := by
    apply max_row_le (n := 63)
    · show OnExt.scores back dot supported b start.mem 64 128 0 (row,(0 : Fin 64),PUnit.unit) = _
      rw [score_row]; simp
    · intro k
      show OnExt.scores back dot supported b start.mem 64 128 0 (row,k,PUnit.unit) = _ ∨
        ∃ y ≤ sigma b, OnExt.scores back dot supported b start.mem 64 128 0 (row,k,PUnit.unit) = _
      rw [score_row]
      by_cases hb : 1 < k.val
      · exact Or.inl (if_pos hb)
      · refine Or.inr ⟨_, ?_, if_neg hb⟩
        split_ifs
        · exact le_rfl
        · exact (sigma_pos b).le
  have w (k : Fin 64) : back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (OnExt.scores back dot supported b start.mem 64 128 0 (row,k,PUnit.unit))
      (Ext.fin (sigma b))) = Ext.fin (weight b k) := by
    rw [score_row]
    unfold weight
    by_cases hb : 1 < k.val
    · rw [if_pos hb, if_pos hb, back_sub_negInf, back_exp_negInf]
    · rw [if_neg hb, if_neg hb, back_sub, back_exp]
  have sum : back.reduceSum (some .fp32) (shape := [64,64]) 1 Bool.true
      (fun i : TileIndex [64,64] => back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
        (OnExt.scores back dot supported b start.mem 64 128 0 i)
        (back.reduceMax (some .fp32) (shape := [64,64]) 1 Bool.true
          (OnExt.scores back dot supported b start.mem 64 128 0) (i.1,(0 : Fin 1),PUnit.unit))))
      (row,(0 : Fin 1),PUnit.unit) = Ext.fin (∑ t, weight b t) := by
    apply sum_row
    intro k
    show back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (OnExt.scores back dot supported b start.mem 64 128 0 (row,k,PUnit.unit))
      (back.reduceMax (some .fp32) (shape := [64,64]) 1 Bool.true
        (OnExt.scores back dot supported b start.mem 64 128 0) (row,(0 : Fin 1),PUnit.unit))) = _
    rw [maximum, w]
  simp only [OnExt.probabilities]
  rw [sum, maximum, w, back_div _ _ _ _ (total_pos b).ne', back_cast]

/-- The stored weight of position 0. -/
def stored (b : Bool) : ℝ := 1 / (1 + (2 : ℝ) ^ (-sigma b * 1.4426950408889634))

alias depthPositive := VeriTile.Bench.Lemmas.Numerics.pos_128

theorem result (b : Bool) :
    OnExt.resultValues back dot supported b start.mem 64 128 0
      (row,⟨0, depthPositive⟩,PUnit.unit) = Ext.fin (stored b) := by
  have product := dot_fin (OnExt.probabilities back dot supported b start.mem 64 128 0)
    (OnExt.vValues start.mem 64 128 0) row (0 : Fin 128)
    (fun t => weight b t / ∑ u, weight b u) (fun t => if t = 0 then 1 else 0)
    (probability_row b) v_first
  simp only [OnExt.resultValues, OnExt.dotValues]
  rw [show (row,(⟨0, depthPositive⟩ : Fin 128),PUnit.unit) =
    (row,(0 : Fin 128),PUnit.unit) from rfl, product, back_cast]
  congr 1
  rw [total]
  simp [weight, stored]

theorem stored_ne : stored Bool.false ≠ stored Bool.true := by
  have r := raw_big
  have t := Real.tanh_lt_one (raw / 50)
  have s : sigma Bool.false < sigma Bool.true := by
    simp only [sigma, if_true, Bool.false_eq_true, if_false]
    linarith
  have e : (2 : ℝ) ^ (-sigma Bool.true * 1.4426950408889634) <
      (2 : ℝ) ^ (-sigma Bool.false * 1.4426950408889634) :=
    Real.rpow_lt_rpow_of_exponent_lt (by norm_num) (by nlinarith)
  have p := Real.rpow_pos_of_pos (show (0:ℝ) < 2 by norm_num) (-sigma Bool.true * 1.4426950408889634)
  have lt : stored Bool.false < stored Bool.true := by
    unfold stored
    exact one_div_lt_one_div_of_lt (by linarith) (by linarith)
  exact ne_of_lt lt

/-! ### Assembly -/

theorem original_source : Kernels.original = OnExt.source Bool.false 16 64 128 := by rfl
theorem candidate_source : Kernels.candidate = OnExt.source Bool.true 16 64 128 := by rfl

alias positive := VeriTile.Bench.Lemmas.Numerics.pos_64

def left : State Ext :=
  (OnExt.execution back dot supported Bool.false (15+1) 64 128 positive start).val
def right : State Ext :=
  (OnExt.execution back dot supported Bool.true (15+1) 64 128 positive start).val

theorem address :
    OnExt.headOffset (15+1) 128 0 ((row,⟨0, depthPositive⟩,PUnit.unit) : TileIndex [64,128]) = 2048 := by
  decide

theorem cell_at (b : Bool) (k : Nat)
    (hk : OnExt.headOffset (15+1) 128 0 ((row,⟨0, depthPositive⟩,PUnit.unit) : TileIndex [64,128]) = k) :
    (OnExt.execution back dot supported b (15+1) 64 128 positive start).val.mem "out" k =
      Cell.mk .bf16 (Ext.fin (stored b)) := by
  subst hk
  rw [OnExt.execution_first back dot supported b 15 64 128 positive depthPositive _ start, result]

theorem left_cell : left.mem "out" 2048 = Cell.mk .bf16 (Ext.fin (stored Bool.false)) :=
  cell_at Bool.false 2048 address

theorem right_cell : right.mem "out" 2048 = Cell.mk .bf16 (Ext.fin (stored Bool.true)) :=
  cell_at Bool.true 2048 address

theorem safe_side (fill : Bool) :
    Safety.traceSafeList back bounds (OnExt.source fill 16 64 128).surfaceBody start :=
  OnExt.source_safe back dot supported fill bounds (by rw [q_bound]) (by rw [k_bound])
    (by rw [v_bound]) (by rw [out_bound]) start

theorem safe_left : ScheduleSafe bounds [job Kernels.original exact plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
  rw [original_source]; exact safe_side _

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate exact plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
  rw [candidate_source]; exact safe_side _

theorem run_left : runSchedule [job Kernels.original exact plans] start = some left := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody start = some left
  rw [original_source]
  exact (OnExt.execution back dot supported Bool.false (15+1) 64 128 positive start).property

theorem run_right : runSchedule [job Kernels.candidate exact plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]
  exact (OnExt.execution back dot supported Bool.true (15+1) 64 128 positive start).property

def spot : TileIndex [131072] := (⟨2048, by decide⟩, PUnit.unit)

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 2048 = Cell.mk .bf16 (Ext.fin (stored Bool.false)))
    (hr : b.mem "out" 2048 = Cell.mk .bf16 (Ext.fin (stored Bool.true))) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 2048) ≠ mapCell id (b.mem "out" 2048)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  exact stored_ne values

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨exact, exact_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, spot, trivial, observed_ne left right left_cell right_cell⟩

end
end VeriTile.Bench.BugDetection.attn_softcap_missing.Rounded
