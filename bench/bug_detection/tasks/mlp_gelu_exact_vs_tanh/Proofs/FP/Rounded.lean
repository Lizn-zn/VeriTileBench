import bench.support.FP.Rounded.Exact
import bench.support.FP.Rounded.Erf
import bench.bug_detection.tasks.mlp_gelu_exact_vs_tanh.Proofs.FP.ExtRun
import bench.bug_detection.tasks.mlp_gelu_exact_vs_tanh.IO
import bench.bug_detection.tasks.mlp_gelu_exact_vs_tanh.FPEquiv

/-! `mlp_gelu_exact_vs_tanh` is inequivalent under the rule table. The
counterexample runs in the backend that never rounds. The only nonzero input
cells are `x[0,0] = 1`, the gate weight `8` and the up and down weights `1` on
the first hidden unit, so output cell 0 is the activation of `8`:
`4·(1 + tanh z)` in the original and `4·(1 + erf b)` in the candidate. Far from
the origin the hyperbolic tangent is closer to one than the error function. -/
namespace VeriTile.Bench.BugDetection.mlp_gelu_exact_vs_tanh.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact
open VeriTile.Triton.FP.GeluComparison
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

theorem supported : OnExt.DotSupport back dot := fun p _ _ _ a b => dot_supported p a b

/-- The value stored in cell 0 of each input region; every other cell is zero. -/
def first (q : RegionName) : ℝ := if q = "gate" then 8 else 1

def start : State Ext where
  mem := fun q a => Cell.mk .bf16 (Ext.fin (if a = 0 then first q else 0))
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))))
  · exact fun j => Ext.fin (if j.1.val = 0 then 1 else 0)
  · exact fun j => Ext.fin (if j.1.val = 0 then 8 else 0)
  · exact fun j => Ext.fin (if j.1.val = 0 then 1 else 0)
  · exact fun j => Ext.fin (if j.1.val = 0 then 1 else 0)

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 2097152 else 0

theorem x_bound : bounds "x" = 2097152 := by simp [bounds, IO.FP.io, IO.core]
theorem gate_bound : bounds "gate" = 2097152 := by simp [bounds, IO.FP.io, IO.core]
theorem up_bound : bounds "up" = 2097152 := by simp [bounds, IO.FP.io, IO.core]
theorem down_bound : bounds "down" = 2097152 := by simp [bounds, IO.FP.io, IO.core]
theorem out_bound : bounds "out" = 2097152 := by simp [bounds, IO.FP.io, IO.core]

theorem valid : OnExt.Bounds bounds :=
  ⟨by rw [x_bound]; decide, by rw [gate_bound], by rw [up_bound], by rw [down_bound],
    by rw [out_bound]; decide⟩

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [32768] at j
      change TileShape.linearIndex [32768] j < bounds "x"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,x_bound]
      exact Nat.lt_trans j.1.isLt (by decide)
    · change TileIndex [2097152] at j
      change TileShape.linearIndex [2097152] j < bounds "gate"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,gate_bound] using j.1.isLt
    · change TileIndex [2097152] at j
      change TileShape.linearIndex [2097152] j < bounds "up"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,up_bound] using j.1.isLt
    · change TileIndex [2097152] at j
      change TileShape.linearIndex [2097152] j < bounds "down"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,down_bound] using j.1.isLt
  · intro o j _
    fin_cases o
    change TileIndex [32768] at j
    change TileShape.linearIndex [32768] j < bounds "out"
    simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,out_bound]
    exact Nat.lt_trans j.1.isLt (by decide)
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i <;> refine ⟨_, rfl, ?_⟩ <;> split_ifs <;> norm_num [standardBound]

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i
  · change TileIndex [32768] at j
    show Cell.mk .bf16 (Ext.fin (if TileShape.linearIndex [32768] j = 0 then first "x" else 0)) =
      Cell.mk .bf16 (Ext.fin (if j.1.val = 0 then 1 else 0))
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero, first]
    rfl
  · change TileIndex [2097152] at j
    show Cell.mk .bf16 (Ext.fin (if TileShape.linearIndex [2097152] j = 0 then first "gate" else 0)) =
      Cell.mk .bf16 (Ext.fin (if j.1.val = 0 then 8 else 0))
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero, first]
    rfl
  · change TileIndex [2097152] at j
    show Cell.mk .bf16 (Ext.fin (if TileShape.linearIndex [2097152] j = 0 then first "up" else 0)) =
      Cell.mk .bf16 (Ext.fin (if j.1.val = 0 then 1 else 0))
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero, first]
    rfl
  · change TileIndex [2097152] at j
    show Cell.mk .bf16 (Ext.fin (if TileShape.linearIndex [2097152] j = 0 then first "down" else 0)) =
      Cell.mk .bf16 (Ext.fin (if j.1.val = 0 then 1 else 0))
    simp only [TileShape.linearIndex, TileShape.product, Nat.mul_one, Nat.add_zero, first]
    rfl

/-! ### Values in row 0 -/

theorem x_row (h : Fin 2048) :
    OnExt.inputTile start.mem ((0 : Fin 16),h,PUnit.unit) = Ext.fin (if h = 0 then 1 else 0) := by
  have e : (0 * 2048 + h.val = 0) ↔ h = 0 := by
    constructor
    · intro k; exact Fin.ext (by simpa using k)
    · rintro rfl; simp
  simp [OnExt.inputTile, start, Cell.read, first, e]

theorem weight_col (q : RegionName) (j : Fin 1024) (h : Fin 2048) :
    OnExt.firstWeight start.mem q (h,j,PUnit.unit) = Ext.fin (if j = 0 ∧ h = 0 then first q else 0) := by
  have e : (j.val * 2048 + h.val = 0) ↔ (j = 0 ∧ h = 0) := by
    constructor
    · intro k; exact ⟨Fin.ext (by simp; omega), Fin.ext (by simp; omega)⟩
    · rintro ⟨rfl, rfl⟩; simp
  simp [OnExt.firstWeight, start, Cell.read, e]

theorem down_col (j : Fin 1024) :
    OnExt.downWeight start.mem (j,(0 : Fin 2048),PUnit.unit) = Ext.fin (if j = 0 then 1 else 0) := by
  have e : (0 * 1024 + j.val = 0) ↔ j = 0 := by
    constructor
    · intro k; exact Fin.ext (by simpa using k)
    · rintro rfl; simp
  simp [OnExt.downWeight, start, Cell.read, first, e]

/-- The first projection: only hidden unit 0 receives the weight. -/
theorem projected_row (q : RegionName) (j : Fin 1024) :
    OnExt.projected back dot (OnExt.inputTile start.mem) (OnExt.firstWeight start.mem q)
      ((0 : Fin 16),j,PUnit.unit) = Ext.fin (if j = 0 then first q else 0) := by
  have product := dot_fin (OnExt.inputTile start.mem) (OnExt.firstWeight start.mem q) (0 : Fin 16) j
    (fun h => if h = 0 then 1 else 0) (fun h => if j = 0 ∧ h = 0 then first q else 0)
    x_row (weight_col q j)
  simp only [OnExt.projected]
  rw [product, back_cast]
  refine congrArg Ext.fin ?_
  rw [Finset.sum_eq_single (0 : Fin 2048)]
  · by_cases hj : j = 0 <;> simp [hj]
  · intro h _ hh; simp [hh]
  · intro h; exact absurd (Finset.mem_univ _) h

/-- The two activations on the reals. -/
def activation (candidate : Bool) (x : ℝ) : ℝ :=
  0.5 * x * (1 + (if candidate then erfReal (x * 0.7071067811865476)
    else Real.tanh (0.7978845608028654 * (x + 0.044715 * x * x * x))))

theorem gelu_fin (candidate : Bool) (x : ℝ) :
    OnExt.gelu back candidate (Ext.fin x) = Ext.fin (activation candidate x) := by
  cases candidate <;>
    simp only [OnExt.gelu, OnExt.sourceArg, back_mul, back_add, back_literal, back_cast, back_tanh,
      back_erf, activation, Bool.false_eq_true, if_true, if_false]

theorem gated_row (candidate : Bool) (j : Fin 1024) :
    OnExt.gated back candidate
      (OnExt.projected back dot (OnExt.inputTile start.mem) (OnExt.firstWeight start.mem "gate"))
      (OnExt.projected back dot (OnExt.inputTile start.mem) (OnExt.firstWeight start.mem "up"))
      ((0 : Fin 16),j,PUnit.unit) =
        Ext.fin (activation candidate (if j = 0 then 8 else 0) * (if j = 0 then 1 else 0)) := by
  have g := projected_row "gate" j
  have u := projected_row "up" j
  simp only [first, if_true] at g
  simp only [first, show ¬ (("up" : RegionName) = "gate") by decide, if_false] at u
  simp only [OnExt.gated]
  rw [g, u, gelu_fin, back_cast, back_mul, back_cast]

theorem result (candidate : Bool) :
    OnExt.projected back dot
      (OnExt.gated back candidate
        (OnExt.projected back dot (OnExt.inputTile start.mem) (OnExt.firstWeight start.mem "gate"))
        (OnExt.projected back dot (OnExt.inputTile start.mem) (OnExt.firstWeight start.mem "up")))
      (OnExt.downWeight start.mem) ((0 : Fin 16),(0 : Fin 2048),PUnit.unit) =
        Ext.fin (activation candidate 8) := by
  have product := dot_fin _ (OnExt.downWeight start.mem) (0 : Fin 16) (0 : Fin 2048)
    (fun j : Fin 1024 => activation candidate (if j = 0 then 8 else 0) * (if j = 0 then 1 else 0))
    (fun j => if j = 0 then 1 else 0) (gated_row candidate) down_col
  simp only [OnExt.projected] at product ⊢
  rw [product, back_cast]
  refine congrArg Ext.fin ?_
  rw [Finset.sum_eq_single (0 : Fin 1024)]
  · simp
  · intro j _ hj; simp [hj]
  · intro h; exact absurd (Finset.mem_univ _) h

theorem activation_ne : activation Bool.false 8 ≠ activation Bool.true 8 := by
  have lt := erf_lt_tanh ((8:ℝ) * 0.7071067811865476)
    (0.7978845608028654 * ((8:ℝ) + 0.044715 * 8 * 8 * 8)) (by norm_num) (by norm_num)
  simp only [activation, Bool.false_eq_true, if_true, if_false]
  intro h
  nlinarith

/-! ### Assembly -/

def left : State Ext := OnExt.finalState back dot Bool.false start
def right : State Ext := OnExt.finalState back dot Bool.true start

theorem cell_zero (candidate : Bool) :
    (OnExt.finalState back dot candidate start).mem "out" 0 =
      Cell.mk .bf16 (Ext.fin (activation candidate 8)) := by
  have h := OnExt.outState_first back dot (OnExt.downState back dot candidate start)
    (OnExt.gated back candidate (OnExt.projectedGate back dot start) (OnExt.projectedUp back dot start))
    (OnExt.downWeight start.mem)
  have v := result candidate
  exact h.trans (congrArg (Cell.mk .bf16) v)

theorem left_cell : left.mem "out" 0 = Cell.mk .bf16 (Ext.fin (activation Bool.false 8)) :=
  cell_zero Bool.false
theorem right_cell : right.mem "out" 0 = Cell.mk .bf16 (Ext.fin (activation Bool.true 8)) :=
  cell_zero Bool.true

theorem safe_left : ScheduleSafe bounds [job Kernels.original exact plans] start := by
  rw [scheduleSafe_singleton]
  exact (OnExt.trace back dot supported Bool.false bounds valid start).2

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate exact plans] start := by
  rw [scheduleSafe_singleton]
  exact (OnExt.trace back dot supported Bool.true bounds valid start).2

theorem run_left : runSchedule [job Kernels.original exact plans] start = some left := by
  rw [runSchedule_singleton]
  exact (OnExt.trace back dot supported Bool.false bounds valid start).1

theorem run_right : runSchedule [job Kernels.candidate exact plans] start = some right := by
  rw [runSchedule_singleton]
  exact (OnExt.trace back dot supported Bool.true bounds valid start).1

def spot : TileIndex [32768] := (⟨0, by decide⟩, PUnit.unit)

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin (activation Bool.false 8)))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin (activation Bool.true 8))) :
    outputCell pair.io vals ⟨0, by decide⟩ spot a ≠ outputCell pair.io vals ⟨0, by decide⟩ spot b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  exact activation_ne values

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨exact, exact_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, spot, trivial, observed_ne left right left_cell right_cell⟩

end
end VeriTile.Bench.BugDetection.mlp_gelu_exact_vs_tanh.Rounded
