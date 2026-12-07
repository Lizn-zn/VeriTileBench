import bench.support.FP.Rounded.Exact
import bench.bug_detection.tasks.attn_window_ignored.Proofs.FP.ExtFullSafety
import bench.bug_detection.tasks.attn_window_ignored.FPEquiv
import bench.support.FP.Lemmas.Numerics.Constants

/-! `attn_window_ignored` is inequivalent under the rule table. The
counterexample runs in the backend that never rounds: queries and keys are
zero, so every unmasked score is equal, and the value rows are the indicator of
position 0. In row 8 the original's sliding window excludes position 0 and it
stores `0`; the candidate attends to positions 0..8 and stores `1/9`. -/
namespace VeriTile.Bench.BugDetection.attn_window_ignored.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact
open VeriTile.Bench.BugDetection.attn_window_ignored.SourceGraph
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
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i)))
  · exact fun _ => Ext.fin 0
  · exact fun _ => Ext.fin 0
  · exact fun j => Ext.fin (if j.1.val < 128 then 1 else 0)

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 32768 else 0

theorem q_bound : bounds "q" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem k_bound : bounds "k" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem v_bound : bounds "v" = 32768 := by simp [bounds, IO.FP.io, IO.core]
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

/-! ### Values in row 8 of head 0 -/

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

def row : Fin 16 := ⟨8, by decide⟩

/-- Position `t` is masked in row 8. -/
def Masked (fill : Bool) (t : Fin 16) : Prop := 8 < t.val ∨ (fill = Bool.false ∧ t.val + 8 ≤ 8)

instance (fill : Bool) (t : Fin 16) : Decidable (Masked fill t) := by unfold Masked; infer_instance

/-- Row 8 of the scores: `0` where attention is allowed, `-∞` where it is masked. -/
theorem score_row (fill : Bool) (t : Fin 16) :
    OnExt.scores back dot supported fill start.mem 16 128 0 (row,t,PUnit.unit) =
      if Masked fill t then Ext.negInf else Ext.fin 0 := by
  have projected : OnExt.dotValues back dot supported (OnExt.qValues start.mem 16 128 0)
      (OnExt.kValues start.mem 16 128 0) (row,t,PUnit.unit) = Ext.fin (∑ _k : Fin 128, (0:ℝ) * 0) :=
    dot_fin _ _ _ _ (fun _ => 0) (fun _ => 0) (fun _ => q_zero _) (fun _ => k_zero _)
  have base : (0:ℝ) < 128 := by norm_num
  simp only [OnExt.scores, projected, OnExt.scale, back_literal, back_pow _ _ _ _ base, back_cast,
    back_mul, back_negInf, mul_zero, Finset.sum_const_zero, zero_mul]
  by_cases hb : Masked fill t
  · rw [if_pos hb, if_pos (show (row.val < t.val ∨ (fill = Bool.false ∧ t.val + 8 ≤ row.val)) from hb),
      back_add_negInf, back_cast_negInf]
  · rw [if_neg hb, if_neg (show ¬ (row.val < t.val ∨ (fill = Bool.false ∧ t.val + 8 ≤ row.val)) from hb),
      back_add, back_cast]
    simp

def allowed (fill : Bool) (t : Fin 16) : ℝ := if Masked fill t then 0 else 1

theorem total (fill : Bool) : ∑ t, allowed fill t = if fill then 9 else 8 := by
  cases fill <;> simp [allowed, Masked, Fin.sum_univ_succ] <;> norm_num

theorem probability_row (fill : Bool) (t : Fin 16) :
    OnExt.probabilities back dot supported fill start.mem 16 128 0 (row,t,PUnit.unit) =
      Ext.fin (allowed fill t / (if fill then 9 else 8)) := by
  have maximum : back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true
      (OnExt.scores back dot supported fill start.mem 16 128 0) (row,(0 : Fin 1),PUnit.unit) =
        Ext.fin 0 := by
    apply max_row_any (n := 15) _ _ (1 : Fin 16)
    · show OnExt.scores back dot supported fill start.mem 16 128 0 (row,(1 : Fin 16),PUnit.unit) = _
      rw [score_row, if_neg]
      cases fill <;> simp [Masked]
    · intro k
      show OnExt.scores back dot supported fill start.mem 16 128 0 (row,k,PUnit.unit) = _ ∨
        OnExt.scores back dot supported fill start.mem 16 128 0 (row,k,PUnit.unit) = _
      rw [score_row]; split_ifs <;> simp
  have weight (k : Fin 16) : back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (OnExt.scores back dot supported fill start.mem 16 128 0 (row,k,PUnit.unit))
      (Ext.fin 0)) = Ext.fin (allowed fill k) := by
    rw [score_row]
    unfold allowed
    by_cases hb : Masked fill k
    · rw [if_pos hb, if_pos hb, back_sub_negInf, back_exp_negInf]
    · rw [if_neg hb, if_neg hb, back_sub]; simp [back_exp_zero]
  have sum : back.reduceSum (some .fp32) (shape := [16,16]) 1 Bool.true
      (fun i : TileIndex [16,16] => back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
        (OnExt.scores back dot supported fill start.mem 16 128 0 i)
        (back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true
          (OnExt.scores back dot supported fill start.mem 16 128 0) (i.1,(0 : Fin 1),PUnit.unit))))
      (row,(0 : Fin 1),PUnit.unit) = Ext.fin (∑ t, allowed fill t) := by
    apply sum_row
    intro k
    show back.unary (some .fp32) .exp (back.binary (some .fp32) .real .sub
      (OnExt.scores back dot supported fill start.mem 16 128 0 (row,k,PUnit.unit))
      (back.reduceMax (some .fp32) (shape := [16,16]) 1 Bool.true
        (OnExt.scores back dot supported fill start.mem 16 128 0) (row,(0 : Fin 1),PUnit.unit))) = _
    rw [maximum, weight]
  have nz : (if fill then (9:ℝ) else 8) ≠ 0 := by cases fill <;> norm_num
  simp only [OnExt.probabilities]
  rw [sum, maximum, weight, total, back_div _ _ _ _ nz, back_cast]

alias depthPositive := VeriTile.Bench.Lemmas.Numerics.pos_128

theorem result (fill : Bool) :
    OnExt.resultValues back dot supported fill start.mem 16 128 0
      (row,⟨0, depthPositive⟩,PUnit.unit) = Ext.fin (if fill then 1 / 9 else 0) := by
  have product := dot_fin (OnExt.probabilities back dot supported fill start.mem 16 128 0)
    (OnExt.vValues start.mem 16 128 0) row (0 : Fin 128)
    (fun t => allowed fill t / (if fill then 9 else 8)) (fun t => if t = 0 then 1 else 0)
    (probability_row fill) v_first
  simp only [OnExt.resultValues, OnExt.dotValues]
  rw [show (row,(⟨0, depthPositive⟩ : Fin 128),PUnit.unit) =
    (row,(0 : Fin 128),PUnit.unit) from rfl, product, back_cast]
  congr 1
  cases fill <;> simp [allowed, Masked]

/-! ### Assembly -/

theorem original_source : Kernels.original = OnExt.source Bool.false 16 16 128 := by rfl
theorem candidate_source : Kernels.candidate = OnExt.source Bool.true 16 16 128 := by rfl

alias positive := VeriTile.Bench.Lemmas.Numerics.pos_16

def left : State Ext :=
  (OnExt.execution back dot supported Bool.false (15+1) 16 128 positive start).val
def right : State Ext :=
  (OnExt.execution back dot supported Bool.true (15+1) 16 128 positive start).val

theorem address : row.val*(15+1)*128 = 16384 := by decide

theorem cell_at (fill : Bool) (k : Nat) (hk : row.val*(15+1)*128 = k) :
    (OnExt.execution back dot supported fill (15+1) 16 128 positive start).val.mem "out" k =
      Cell.mk .bf16 (Ext.fin (if fill then 1 / 9 else 0)) := by
  subst hk
  rw [OnExt.execution_at back dot supported fill 15 16 128 row positive depthPositive start, result]

theorem left_cell : left.mem "out" 16384 = Cell.mk .bf16 (Ext.fin 0) := by
  have h := cell_at Bool.false 16384 address
  simp only [Bool.false_eq_true, if_false] at h
  exact h

theorem right_cell : right.mem "out" 16384 = Cell.mk .bf16 (Ext.fin (1 / 9)) := by
  have h := cell_at Bool.true 16384 address
  simp only [if_true] at h
  exact h

theorem safe_side (fill : Bool) :
    Safety.traceSafeList back bounds (OnExt.source fill 16 16 128).surfaceBody start :=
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
  exact (OnExt.execution back dot supported Bool.false (15+1) 16 128 positive start).property

theorem run_right : runSchedule [job Kernels.candidate exact plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]
  exact (OnExt.execution back dot supported Bool.true (15+1) 16 128 positive start).property

def spot : TileIndex [32768] := (⟨16384, by decide⟩, PUnit.unit)

theorem observed_ne (a b : State Ext) (hl : a.mem "out" 16384 = Cell.mk .bf16 (Ext.fin 0))
    (hr : b.mem "out" 16384 = Cell.mk .bf16 (Ext.fin (1 / 9))) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 16384) ≠ mapCell id (b.mem "out" 16384)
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
end VeriTile.Bench.BugDetection.attn_window_ignored.Rounded
