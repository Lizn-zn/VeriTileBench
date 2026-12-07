import bench.support.FP.Rounded.Single
import bench.bug_detection.tasks.gemma_one_plus_w_bf16.Proofs.FP.ExtExecution
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.RMSNorm.Model
import bench.support.FP.Lemmas.RMSNorm.Rounded
import bench.bug_detection.tasks.gemma_one_plus_w_bf16.IO
import bench.bug_detection.tasks.gemma_one_plus_w_bf16.FPEquiv
import bench.support.FP.Lemmas.OnePlusWeightNorm.Rounded
set_option autoImplicit false
/-! `gemma_one_plus_w_bf16` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Every input element is one and every weight is `2^-8 + 2^-22`. The
normalised activation `z` is just below one. The original stores the bf16
rounding of `z·(1 + w)`, which stays below the midpoint `1 + 2^-8` and rounds
to `1`. The candidate rounds the two factors first: `z` becomes `1` and
`1 + w`, just above the midpoint, becomes `1 + 2^-7`, so it stores `1 + 2^-7`. -/
namespace VeriTile.Bench.BugDetection.gemma_one_plus_w_bf16.Rounded
open VeriTile.Bench.Lemmas.OnePlusWeightNorm VeriTile.Bench.Lemmas.OnePlusWeightNorm.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.BugDetection.gemma_one_plus_w_bf16.SourceGraph
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset Generic.normalized
  Generic.sumSquares Generic.widenedInput)
open VeriTile.Bench.Lemmas.RMSNorm.Rounded (t0 rr rr_pos rr_le_one rr_ge rsqrt_value)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

/-- The weight `2^-8 + 2^-22`, an fp32 value. -/
def W : ℝ := 16385 / 4194304

/-- The scale `1 + w`, just above the bf16 midpoint `1 + 2^-8`. -/
def S : ℝ := 1.0 + W

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))
  · exact fun _ => Ext.fin 1
  · exact fun _ => Ext.fin W

def start : State Ext where
  mem := fun q _ =>
    if q = "x" then Cell.mk .bf16 (Ext.fin 1)
    else if q = "weight" then Cell.mk .real (Ext.fin W)
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

def bounds (q : RegionName) : Nat := if q ∈ (IO.FP.io Ext).buffers then 32768 else 0

theorem x_bound : bounds "x" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem w_bound : bounds "weight" = 32768 := by simp [bounds, IO.FP.io, IO.core]
theorem y_bound : bounds "out" = 32768 := by simp [bounds, IO.FP.io, IO.core]

theorem in_bounds : (IO.FP.io Ext).InBounds bounds vals := by
  refine ⟨?_,?_,?_,?_⟩
  · intro r outside
    simp only [bounds, if_neg outside]
  · intro i j _
    fin_cases i
    · change TileIndex [32768] at j
      change TileShape.linearIndex [32768] j < bounds "x"
      simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,x_bound] using j.1.isLt
    · change TileIndex [2048] at j
      change TileShape.linearIndex [2048] j < bounds "weight"
      simp only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,w_bound]
      exact Nat.lt_trans j.1.isLt (by decide)
  · intro o j _
    fin_cases o
    change TileIndex [32768] at j
    change TileShape.linearIndex [32768] j < bounds "out"
    simpa only [TileShape.linearIndex,TileShape.product,Nat.mul_one,Nat.add_zero,y_bound] using j.1.isLt
  · intro k
    fin_cases k

theorem standard_inputs : StandardInputs (IO.FP.io Ext) vals := by
  intro i j _
  fin_cases i
  · exact ⟨1, rfl, by norm_num [standardBound]⟩
  · exact ⟨W, rfl, by norm_num [standardBound, W]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i <;> rfl

theorem read_x (n : Nat) : (start.mem "x" n).read .bf16 = Ext.fin 1 := by
  simp [start, Cell.read]

theorem read_w (n : Nat) : (start.mem "weight" n).read .real = Ext.fin W := by
  simp [start, Cell.read]

theorem widened (rows width : Nat) :
    Generic.widenedInput back rows width start = fun _ => Ext.fin 1 := by
  funext i
  simp only [Generic.widenedInput, read_x, back_widen]

/-! ### Real facts -/

theorem load_W : nearestIn ⟨24, 127, -150⟩ W = Ext.fin W := by
  have h := nearestIn_rep ⟨24, 127, -150⟩ (by norm_num) 16385 (-22) (by norm_num) (by norm_num [Format.jmin])
    (by rw [abs_of_pos (by norm_num)]; norm_num)
  have e : ((16385 : ℤ) : ℝ) * (2 : ℝ) ^ (-22 : ℤ) = W := by norm_num [W]
  rw [e] at h; exact h

/-- The scale rounds up to `1 + 2^-7` in bf16. -/
theorem round_S : roundP 8 S = 129 / 128 := by
  have h := roundP_unit (p := 8) (by norm_num) (x := S) (by norm_num [S, W]) (by norm_num [S, W]) 129
    (rne_unique _ _ (Or.inl (by norm_num [S, W, abs_lt])))
  rw [h]; norm_num

/-- The exact product stays at or below the midpoint and rounds to at most one. -/
theorem round_product : roundP 8 (rr * S) ≤ 1 := by
  have mid : roundP 8 (257 / 256 : ℝ) = 1 := by
    have h := roundP_unit (p := 8) (by norm_num) (x := (257 / 256 : ℝ)) (by norm_num) (by norm_num) 128
      (rne_unique _ _ (Or.inr ⟨by norm_num, by decide⟩))
    rw [h]; norm_num
  have hi := rr_upper
  have below : rr * S ≤ 257 / 256 := by
    have sp : (0 : ℝ) < S := by norm_num [S, W]
    have : (1 - 1 / 4194304 : ℝ) * S ≤ 257 / 256 := by norm_num [S, W]
    nlinarith
  have m := roundP_mono (p := 8) (by norm_num) below
  rw [mid] at m; exact m

/-! ### The two stored values -/

theorem normalized_value (i : TileIndex [16,2048]) :
    Generic.normalized back 16 2048 2048.0 start i = Ext.fin (1 * rr) := by
  have nz : (2048.0 : ℝ) ≠ 0 := by norm_num
  have h1 : ¬ ((2048 : ℝ) * (1 * 1) / 2048.0 + 0.000001 < 0) := by norm_num
  have h2 : ¬ ((2048 : ℝ) * (1 * 1) / 2048.0 + 0.000001 = 0) := by norm_num
  simp only [Generic.normalized, Generic.sumSquares, widened, back_mul, rowSum_const, back_literal,
    back_div _ _ nz, back_add, back_rsqrt, Nat.cast_ofNat, h1, h2, if_false]
  rw [show (1 : ℝ) / Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001) = t0 from rfl, rsqrt_value]
  simp only [back_mul]

theorem scale_value (j : Nat) : OnExt.gemmaScale back start j = Ext.fin S := by
  simp only [OnExt.gemmaScale, read_w, back_load, load_W, back_literal, back_add, S]

theorem product_range : (1 : ℝ) / 2 ≤ |1 * rr * S| ∧ |1 * rr * S| ≤ 2 := by
  have lo := rr_lower
  have hi := rr_upper
  have s1 : (1 : ℝ) ≤ S := by norm_num [S, W]
  have s2 : S ≤ 3 / 2 := by norm_num [S, W]
  have pos : (0 : ℝ) < 1 * rr * S := by nlinarith
  rw [abs_of_pos pos]
  constructor <;> nlinarith

/-- Original: one rounding of the exact product. -/
theorem original_value (i : TileIndex [16,2048]) :
    OnExt.result back Bool.false 16 2048 start i = Ext.fin (roundP 8 (1 * rr * S)) := by
  simp only [OnExt.result, normalized_value, scale_value, Bool.false_eq_true, if_false, back_mul, back_store]
  exact nearestIn_small _ _ product_range.1 product_range.2 (by norm_num) (by norm_num [Format.jmin])

/-- Candidate: both factors are rounded to bf16 before the bf16 product. -/
theorem candidate_value (i : TileIndex [16,2048]) :
    OnExt.result back Bool.true 16 2048 start i = Ext.fin (129 / 128) := by
  have lo := rr_lower
  have hi := rr_upper
  have zr : nearestIn ⟨8, 127, -134⟩ (1 * rr) = Ext.fin 1 := by
    rw [one_mul, nearestIn_small _ _ (by rw [abs_of_pos rr_pos]; linarith) (by rw [abs_of_pos rr_pos]; linarith)
      (by norm_num) (by norm_num [Format.jmin]), round_rr]
  have sr : nearestIn ⟨8, 127, -134⟩ S = Ext.fin (129 / 128) := by
    rw [nearestIn_small _ _ (by rw [abs_of_pos] <;> norm_num [S, W]) (by rw [abs_of_pos] <;> norm_num [S, W])
      (by norm_num) (by norm_num [Format.jmin]), round_S]
  have keep : nearestIn ⟨8, 127, -134⟩ (1 * (129 / 128)) = Ext.fin (129 / 128) := by
    have h := nearestIn_rep ⟨8, 127, -134⟩ (by norm_num) 129 (-7) (by norm_num) (by norm_num [Format.jmin])
      (by rw [abs_of_pos (by norm_num)]; norm_num)
    have e : ((129 : ℤ) : ℝ) * (2 : ℝ) ^ (-7 : ℤ) = 1 * (129 / 128) := by norm_num
    rw [e] at h; rw [h, one_mul]
  simp only [OnExt.result, normalized_value, scale_value, if_true, back_store, zr, sr, back_mul16, keep]

theorem stored_lt : roundP 8 (1 * rr * S) < 129 / 128 := by
  have h := round_product
  rw [one_mul]
  linarith

/-! ### Assembly -/

theorem original_source : Kernels.original = source Bool.false 16 2048 := by rfl
theorem candidate_source : Kernels.candidate = source Bool.true 16 2048 := by rfl

def left : State Ext := (OnExt.execution back Bool.false 16 2048 start).val
def right : State Ext := (OnExt.execution back Bool.true 16 2048 start).val

theorem left_cell : left.mem "out" 0 = Cell.mk .bf16 (Ext.fin (roundP 8 (1 * rr * S))) := by
  have h := OnExt.output_cell back Bool.false 16 2048 start (⟨0, by decide⟩,⟨0, by decide⟩,PUnit.unit)
  simp only [offset, Nat.zero_mul, Nat.zero_add, original_value] at h
  unfold left
  exact h

theorem right_cell : right.mem "out" 0 = Cell.mk .bf16 (Ext.fin (129 / 128)) := by
  have h := OnExt.output_cell back Bool.true 16 2048 start (⟨0, by decide⟩,⟨0, by decide⟩,PUnit.unit)
  simp only [offset, Nat.zero_mul, Nat.zero_add, candidate_value] at h
  unfold right
  exact h

theorem safe_side (c : Bool) :
    Safety.traceSafeList back bounds (source c 16 2048).surfaceBody start :=
  OnExt.safe back c 16 2048 bounds (by rw [x_bound]) (by rw [w_bound]; decide) (by rw [y_bound]) start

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
  exact (OnExt.execution back Bool.false 16 2048 start).property

theorem run_right : runSchedule [job Kernels.candidate N plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]
  exact (OnExt.execution back Bool.true 16 2048 start).property

theorem observed_ne (a b : State Ext)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin (roundP 8 (1 * rr * S))))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin (129 / 128))) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  exact absurd values (ne_of_lt stored_lt)

theorem inequivalent : pair.Inequivalent :=
  pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) <|
  ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right left_cell right_cell⟩

end
end VeriTile.Bench.BugDetection.gemma_one_plus_w_bf16.Rounded

