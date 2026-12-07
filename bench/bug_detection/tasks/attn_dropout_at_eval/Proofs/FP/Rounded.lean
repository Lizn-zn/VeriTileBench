import bench.support.FP.Rounded.Exact
import bench.bug_detection.tasks.attn_dropout_at_eval.Proofs.FP.ExtFullSafety
import bench.bug_detection.tasks.attn_dropout_at_eval.FPEquiv
import bench.support.FP.Lemmas.Numerics.Constants

/-! `attn_dropout_at_eval` is inequivalent under the rule table. The
counterexample runs in the backend that never rounds: queries and keys are
zero, the value rows are the indicator of position 0 and the keep mask is all
true. In row 0 the original stores the attention weight `1`; the candidate
rescales it and stores `1.1111111111111112`. -/
namespace VeriTile.Bench.BugDetection.attn_dropout_at_eval.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact
open VeriTile.Bench.BugDetection.attn_dropout_at_eval.SourceGraph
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
    else if q = "dropout_keep" then Cell.mk .bool Bool.true
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))))
  · exact fun _ => Ext.fin 0
  · exact fun _ => Ext.fin 0
  · exact fun j => Ext.fin (if j.1.val < 128 then 1 else 0)
  · exact fun _ => Bool.true

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 32768 else 0

theorem q_bound : bounds "q" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem k_bound : bounds "k" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem v_bound : bounds "v" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem keep_bound : bounds "dropout_keep" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem out_bound : bounds "out" = 32768 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [32768] at j
      change TileShape.linearIndex [32768] j < bounds "q"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,q_bound] using j.1.isLt
    · change TileIndex [32768] at j
      change TileShape.linearIndex [32768] j < bounds "k"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,k_bound] using j.1.isLt
    · change TileIndex [32768] at j
      change TileShape.linearIndex [32768] j < bounds "v"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,v_bound] using j.1.isLt
    · change TileIndex [4096] at j
      change TileShape.linearIndex [4096] j < bounds "dropout_keep"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,keep_bound]
      exact Nat.lt_trans j.1.isLt (by decide)
  · intro o j _
    fin_cases o
    change TileIndex [32768] at j
    change TileShape.linearIndex [32768] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,out_bound] using j.1.isLt
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact ⟨0, rfl, by norm_num [standardBound]⟩
  · exact ⟨0, rfl, by norm_num [standardBound]⟩
  · refine ⟨_, rfl, ?_⟩
    split_ifs <;> norm_num [standardBound]
  · trivial

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  · rfl
  · rfl
  · change TileIndex [32768] at j
    show (if ("v" : RegionName) = "v"
        then Cell.mk .bf16 (Ext.fin (if TileShape.linearIndex [32768] j < 128 then 1 else 0))
        else Cell.mk .bf16 (Ext.fin 0)) = Cell.mk .bf16 (Ext.fin (if j.1.val < 128 then 1 else 0))
    rw [if_pos rfl]
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero]
  · rfl

/-! ### Values in row 0 of head 0 -/

theorem q_zero (i : TileIndex [16,128]) : OnExt.qValues start.mem 16 128 0 i = Ext.fin 0 := by
  simp [OnExt.qValues, start, Cell.read]
theorem k_zero (i : TileIndex [128,16]) : OnExt.kValues start.mem 16 128 0 i = Ext.fin 0 := by
  simp [OnExt.kValues, start, Cell.read]
theorem v_first (t : Fin 16) :
    OnExt.vValues start.mem 16 128 0 (t,(0 : Fin 128),PUnit.unit) =
      Ext.fin (if t = 0 then 1 else 0) := by
  have e : (t.val * 128 < 128) ↔ t = 0 := by
    constructor
    · intro h; exact Fin.ext (by simp; omega)
    · rintro rfl; simp
  simp [OnExt.vValues, start, Cell.read, e]

theorem keep (n : Nat) : Cell.read .bool (start.mem "dropout_keep" n) = Bool.true := by
  simp [start, Cell.read]

/-- Row 0 of the scores: `0` at position 0, `-∞` at the masked later positions. -/
theorem score_row (fill : Bool) (t : Fin 16) :
    OnExt.scores back dot supported fill start.mem 16 128 0 ((0 : Fin 16),t,PUnit.unit) =
      if 0 < t.val then Ext.negInf else Ext.fin 0 := by
  have projected : OnExt.dotValues back dot supported (OnExt.qValues start.mem 16 128 0)
      (OnExt.kValues start.mem 16 128 0) ((0 : Fin 16),t,PUnit.unit) = Ext.fin (∑ _k : Fin 128, (0:ℝ) * 0) :=
    dot_fin _ _ _ _ (fun _ => 0) (fun _ => 0) (fun _ => q_zero _) (fun _ => k_zero _)
  have base : (0:ℝ) < 128 := by norm_num
  simp only [OnExt.scores, projected, OnExt.scale, back_literal, back_pow _ _ _ _ base, back_cast,
    back_mul, back_negInf, mul_zero, Finset.sum_const_zero, zero_mul, Fin.val_zero]
  split_ifs <;> simp [back_add, back_add_negInf, back_cast, back_cast_negInf]

def allowed (t : Fin 16) : ℝ := if 0 < t.val then 0 else 1

theorem total : ∑ t, allowed t = 1 := by
  simp [allowed, Fin.sum_univ_succ]

theorem probability_row (t : Fin 16) :
    OnExt.probabilities back dot supported Bool.false start.mem 16 128 0 ((0 : Fin 16),t,PUnit.unit) =
      Ext.fin (allowed t) := by
  have maximum : back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true
      (OnExt.scores back dot supported Bool.false start.mem 16 128 0) ((0 : Fin 16),(0 : Fin 1),PUnit.unit) =
        Ext.fin 0 := by
    apply max_row (n := 15)
    · show OnExt.scores back dot supported Bool.false start.mem 16 128 0 ((0 : Fin 16),(0 : Fin 16),PUnit.unit) = _
      rw [score_row]; simp
    · intro k
      show OnExt.scores back dot supported Bool.false start.mem 16 128 0 ((0 : Fin 16),k,PUnit.unit) = _ ∨
        OnExt.scores back dot supported Bool.false start.mem 16 128 0 ((0 : Fin 16),k,PUnit.unit) = _
      rw [score_row]; split_ifs <;> simp
  have weight (k : Fin 16) : back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (OnExt.scores back dot supported Bool.false start.mem 16 128 0 ((0 : Fin 16),k,PUnit.unit))
      (Ext.fin 0)) = Ext.fin (allowed k) := by
    rw [score_row]
    unfold allowed
    by_cases hb : 0 < k.val
    · rw [if_pos hb, if_pos hb, back_sub_negInf, back_exp_negInf]
    · rw [if_neg hb, if_neg hb, back_sub]; simp [back_exp_zero]
  have sum : back.reduceSum (some .fp32) (shape := [16,16]) 1 Bool.true
      (fun i : TileIndex [16,16] => back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
        (OnExt.scores back dot supported Bool.false start.mem 16 128 0 i)
        (back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true
          (OnExt.scores back dot supported Bool.false start.mem 16 128 0) (i.1,(0 : Fin 1),PUnit.unit))))
      ((0 : Fin 16),(0 : Fin 1),PUnit.unit) = Ext.fin (∑ t, allowed t) := by
    apply sum_row
    intro k
    show back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (OnExt.scores back dot supported Bool.false start.mem 16 128 0 ((0 : Fin 16),k,PUnit.unit))
      (back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true
        (OnExt.scores back dot supported Bool.false start.mem 16 128 0) ((0 : Fin 16),(0 : Fin 1),PUnit.unit))) = _
    rw [maximum, weight]
  have nz : (1:ℝ) ≠ 0 := one_ne_zero
  simp only [OnExt.probabilities]
  rw [sum, maximum, weight, total, back_div _ _ _ _ nz, back_cast, div_one]

/-- The rescaling factor of the candidate. -/
def factor (drop : Bool) : ℝ := if drop then 1.1111111111111112 else 1

theorem post_row (drop : Bool) (t : Fin 16) :
    OnExt.postProbabilities back dot supported drop start.mem 16 128 0 ((0 : Fin 16),t,PUnit.unit) =
      Ext.fin (allowed t * factor drop) := by
  have h := probability_row t
  cases drop
  · simp only [OnExt.postProbabilities, Bool.false_eq_true, if_false, factor, mul_one]
    exact h
  · simp only [OnExt.postProbabilities, if_true, keep, back_literal, factor]
    refine (congrArg (fun z => back.cast none .bf16 .bf16
      (back.binary (some .fp32) .bf16 .mul z (Ext.fin 1.1111111111111112))) h).trans ?_
    simp only [back_mul, back_cast]

theorem result (fill : Bool) :
    OnExt.resultValues back dot supported fill start.mem 16 128 0
      (⟨0, by decide⟩,⟨0, by decide⟩,PUnit.unit) = Ext.fin (factor fill) := by
  have product := dot_fin (OnExt.postProbabilities back dot supported fill start.mem 16 128 0)
    (OnExt.vValues start.mem 16 128 0) (0 : Fin 16) (0 : Fin 128)
    (fun t => allowed t * factor fill) (fun t => if t = 0 then 1 else 0)
    (post_row fill) v_first
  simp only [OnExt.resultValues, OnExt.dotValues]
  rw [show ((⟨0, by decide⟩ : Fin 16),(⟨0, by decide⟩ : Fin 128),PUnit.unit) =
    ((0 : Fin 16),(0 : Fin 128),PUnit.unit) from rfl, product, back_cast]
  congr 1
  simp [allowed]

/-! ### Assembly -/

theorem original_source : Kernels.original = OnExt.source Bool.false 16 16 128 := by rfl
theorem candidate_source : Kernels.candidate = OnExt.source Bool.true 16 16 128 := by rfl

alias positive := VeriTile.Bench.Lemmas.Numerics.pos_16
alias depthPositive := VeriTile.Bench.Lemmas.Numerics.pos_128

def left : State Ext :=
  (OnExt.execution back dot supported Bool.false (15+1) 16 128 positive start).val
def right : State Ext :=
  (OnExt.execution back dot supported Bool.true (15+1) 16 128 positive start).val

theorem result_at (fill : Bool) :
    OnExt.resultValues back dot supported fill start.mem 16 128 0
      (⟨0, positive⟩,⟨0, depthPositive⟩,PUnit.unit) = Ext.fin (factor fill) :=
  result fill

theorem cell_zero (fill : Bool) :
    (OnExt.execution back dot supported fill (15+1) 16 128 positive start).val.mem "out" 0 =
      Cell.mk .bf16 (Ext.fin (factor fill)) := by
  rw [OnExt.execution_zero back dot supported fill 15 16 128 positive depthPositive start, result_at]

theorem left_cell : left.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1) := by
  have h := cell_zero Bool.false
  simp only [factor, Bool.false_eq_true, if_false] at h
  exact h

theorem right_cell : right.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1.1111111111111112) := by
  have h := cell_zero Bool.true
  simp only [factor, if_true] at h
  exact h

theorem safe_side (fill : Bool) :
    Safety.traceSafeList back bounds (OnExt.source fill 16 16 128).surfaceBody start :=
  OnExt.source_safe back dot supported fill bounds (by rw [q_bound]) (by rw [k_bound])
    (by rw [v_bound]) (by rw [keep_bound]; decide) (by rw [out_bound]) start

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
  exact (OnExt.execution back dot supported Bool.false (15+1) 16 128 positive start).property

theorem run_right : runSchedule [job Kernels.candidate exact plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]
  exact (OnExt.execution back dot supported Bool.true (15+1) 16 128 positive start).property

def spot : TileIndex [32768] := (⟨0, by decide⟩, PUnit.unit)

theorem observed_ne (a b : State Ext) (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1.1111111111111112)) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  norm_num at values

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨exact, exact_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, spot, trivial, observed_ne left right left_cell right_cell⟩

end
end VeriTile.Bench.BugDetection.attn_dropout_at_eval.Rounded
