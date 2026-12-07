import bench.support.FP.Rounded.Single
import bench.bug_detection.tasks.rmsnorm_no_upcast.Proofs.FP.ExtExecution
import bench.support.FP.Lemmas.OnePlusWeightNorm.Rounded
import bench.bug_detection.tasks.rmsnorm_no_upcast.IO
import bench.bug_detection.tasks.rmsnorm_no_upcast.FPEquiv
import bench.support.FP.Lemmas.RotaryAngle.RoundedNearest
import bench.support.FP.Lemmas.Numerics.Constants

/-! `rmsnorm_no_upcast` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Every input element and every weight is one. The original sums the
2048 squares in fp32, gets a mean of one and stores `1`. The candidate sums in
bf16: once the running sum reaches `256`, adding one lands on the midpoint
`257` and rounds back to `256`. Its mean is `1/8`, so it stores a value of at
least `5/2`. -/
namespace VeriTile.Bench.BugDetection.rmsnorm_no_upcast.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.BugDetection.rmsnorm_no_upcast.SourceGraph
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph (offset Generic.normalized
  Generic.sumSquares Generic.widenedInput Generic.result Generic.scale Generic.execution Generic.output_cell
  Generic.safe)
open VeriTile.Bench.Lemmas.RMSNorm.Rounded (t0 rr rr_pos rr_le_one rr_ge rsqrt_value)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- The task's public pair of programs. -/
abbrev pair : Pair := original.pair candidate

def vals : (IO.FP.io Ext).Inputs := by
  refine Fin.cases ?_ (Fin.cases ?_ (fun i => Fin.elim0 i))
  · exact fun _ => Ext.fin 1
  · exact fun _ => Ext.fin 1

def start : State Ext where
  mem := fun q _ =>
    if q = "x" then Cell.mk .bf16 (Ext.fin 1)
    else if q = "weight" then Cell.mk .real (Ext.fin 1)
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
  · exact ⟨1, rfl, by norm_num [standardBound]⟩

theorem input_cells : (IO.FP.io Ext).InputCells vals start := by
  intro i j _
  fin_cases i <;> rfl

theorem read_x (n : Nat) : (start.mem "x" n).read .bf16 = Ext.fin 1 := by
  simp [start, Cell.read]

theorem read_w (n : Nat) : (start.mem "weight" n).read .real = Ext.fin 1 := by
  simp [start, Cell.read]

/-! ### Rounding facts -/

abbrev f8 : Format := ⟨8, 127, -134⟩
abbrev f24 : Format := ⟨24, 127, -150⟩

alias rep := VeriTile.Triton.FP.RotaryPair.Nearest.rep

theorem near8 (z k : ℤ) (hz : |z| ≤ 2 ^ 8) (hk : -133 ≤ k) (hi : |(z : ℝ) * (2 : ℝ) ^ k| < (2 : ℝ) ^ (128 : ℤ))
    (x : ℝ) (e : (z : ℝ) * (2 : ℝ) ^ k = x) : nearestIn f8 x = Ext.fin x := by
  subst e
  exact nearestIn_rep f8 (by norm_num) z k hz (by simpa [Format.jmin] using hk) (by simpa using hi)

theorem near24 (z k : ℤ) (hz : |z| ≤ 2 ^ 24) (hk : -149 ≤ k) (hi : |(z : ℝ) * (2 : ℝ) ^ k| < (2 : ℝ) ^ (128 : ℤ))
    (x : ℝ) (e : (z : ℝ) * (2 : ℝ) ^ k = x) : nearestIn f24 x = Ext.fin x := by
  subst e
  exact nearestIn_rep f24 (by norm_num) z k hz (by simpa [Format.jmin] using hk) (by simpa using hi)

theorem one8 : nearestIn f8 1 = Ext.fin 1 :=
  near8 1 0 (by norm_num) (by norm_num) (by norm_num) 1 (by norm_num)

theorem one24 : nearestIn f24 1 = Ext.fin 1 :=
  near24 1 0 (by norm_num) (by norm_num) (by norm_num) 1 (by norm_num)

alias log_257 := VeriTile.Bench.Lemmas.Numerics.log2_abs_257

/-- `257` is the midpoint of `256` and `258`; ties go to the even significand. -/
theorem round_257 : roundP 8 257 = 256 := by
  have j : lastBit 8 (257 : ℝ) = 1 := by unfold lastBit; rw [log_257]; norm_num
  unfold roundP
  rw [j]
  have h : rne ((257 : ℝ) / (2 : ℝ) ^ (1 : ℤ)) = 128 :=
    rne_unique _ _ (Or.inr ⟨by norm_num, by decide⟩)
  rw [h]; norm_num

theorem near_257 : nearestIn f8 257 = Ext.fin 256 := by
  rw [nearestIn_mid f8 257 (by rw [abs_of_pos (by norm_num)]; norm_num)
    (by rw [abs_of_pos (by norm_num)]; norm_num) (by norm_num) (by norm_num [Format.jmin]), round_257]

/-- A bf16 sum of ones along a seeded chain saturates at `256`. -/
theorem seed_ones {n : Nat} (l : List (Fin n)) :
    treeSum N none .bf16 none (fun _ => Ext.fin 1) (FP.Equational.ReductionTree.ofList l) =
      Ext.fin ((min l.length 256 : ℕ) : ℝ) := by
  induction l with
  | nil =>
      simp only [FP.Equational.ReductionTree.ofList, List.foldr_nil, treeSum, bf16_zero, List.length_nil,
        Nat.zero_min, Nat.cast_zero]
  | cons i rest ih =>
      have step : treeSum N none .bf16 none (fun _ => Ext.fin 1)
          (FP.Equational.ReductionTree.ofList (i :: rest)) =
          N.apply none none .bf16 ((Ext.fin 1).add
            (treeSum N none .bf16 none (fun _ => Ext.fin 1) (FP.Equational.ReductionTree.ofList rest))) := rfl
      rw [step, ih]
      simp only [Ext.add, bf16_apply, List.length_cons]
      by_cases small : rest.length < 256
      · rw [Nat.min_eq_left small.le, Nat.min_eq_left (by omega)]
        have len : ((rest.length : ℝ)) < 256 := by exact_mod_cast small
        have h := near8 ((rest.length : ℤ) + 1) 0 (by rw [abs_of_nonneg (by positivity)]; norm_num; omega)
          (by norm_num)
          (by rw [abs_of_nonneg (by positivity)]; push_cast; norm_num; linarith) (1 + (rest.length : ℝ))
          (by push_cast; ring)
        rw [h]; congr 1; push_cast; ring
      · rw [Nat.min_eq_right (by omega), Nat.min_eq_right (by omega)]
        have e : (1 : ℝ) + ((256 : ℕ) : ℝ) = 257 := by norm_num
        rw [e, near_257]; norm_num

theorem supported : OnExt.HasTypedSum back := by
  intro shape ax keep a
  rfl

theorem back_mul16n (a b : ℝ) :
    back.binary none .bf16 .mul (.fin a) (.fin b) = nearestIn f8 (a * b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.mul]

/-! ### The original stores one -/

theorem widened (rows width : Nat) :
    Generic.widenedInput back rows width start = fun _ => Ext.fin 1 := by
  funext i
  simp only [Generic.widenedInput, read_x, back_widen]

theorem original_value (i : TileIndex [16,2048]) :
    Generic.result back Bool.false 16 2048 2048.0 start i = Ext.fin 1 := by
  have nz : (2048.0 : ℝ) ≠ 0 := by norm_num
  have h1 : ¬ ((2048 : ℝ) * (1 * 1) / 2048.0 + 0.000001 < 0) := by norm_num
  have h2 : ¬ ((2048 : ℝ) * (1 * 1) / 2048.0 + 0.000001 = 0) := by norm_num
  have lo := VeriTile.Bench.Lemmas.OnePlusWeightNorm.Rounded.rr_lower
  have hi := VeriTile.Bench.Lemmas.OnePlusWeightNorm.Rounded.rr_upper
  simp only [Generic.result, Generic.scale, Generic.normalized, Generic.sumSquares, widened,
    back_mul, rowSum_const, back_literal, back_div _ _ nz, back_add, back_rsqrt, read_w,
    back_load, one24, back_store, Bool.false_eq_true, if_false, Nat.cast_ofNat, h1, h2]
  rw [show (1 : ℝ) / Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001) = t0 from rfl, rsqrt_value]
  simp only [back_mul, back_store, one_mul]
  rw [nearestIn_small _ _ (by rw [abs_of_pos rr_pos]; linarith) (by rw [abs_of_pos rr_pos]; linarith)
    (by norm_num) (by norm_num [Format.jmin]), VeriTile.Bench.Lemmas.OnePlusWeightNorm.Rounded.round_rr]

/-! ### The candidate stores at least `5/2` -/

theorem input_value (i : TileIndex [16,2048]) : OnExt.bfInput back 16 2048 start i = Ext.fin 1 := by
  simp only [OnExt.bfInput, read_x, back_cast16, one8]

theorem squares_value : OnExt.squares back 16 2048 start = fun _ => Ext.fin 1 := by
  funext i
  simp only [OnExt.squares, input_value, back_mul16n, mul_one, one8]

theorem sum_const (rows width : Nat) (i : TileIndex [rows,1]) :
    OnExt.typedSum back (shape := [rows,width]) 1 Bool.true (fun _ => Ext.fin 1) i =
      Ext.fin ((min width 256 : ℕ) : ℝ) := by
  show treeSum N none .bf16 none (fun _ => Ext.fin 1)
    (FP.Equational.ReductionTree.ofList (List.finRange width)) = _
  rw [seed_ones, List.length_finRange]

theorem sum_value (i : TileIndex [16,1]) : OnExt.rowSum back 16 2048 start i = Ext.fin 256 := by
  unfold OnExt.rowSum
  rw [squares_value, sum_const]
  norm_num

theorem in8 {lo hi x : ℝ} (rlo : roundP 8 lo = lo) (rhi : roundP 8 hi = hi)
    (pos : (2 : ℝ) ^ (-100 : ℤ) ≤ lo) (top : hi ≤ (2 : ℝ) ^ (100 : ℤ)) (hx : lo ≤ x) (hx' : x ≤ hi) :
    In lo hi (nearestIn f8 x) :=
  near_in f8 (by norm_num) (by norm_num) (by norm_num [Format.jmin]) rlo rhi pos top hx hx'

theorem in24 {lo hi x : ℝ} (rlo : roundP 24 lo = lo) (rhi : roundP 24 hi = hi)
    (pos : (2 : ℝ) ^ (-100 : ℤ) ≤ lo) (top : hi ≤ (2 : ℝ) ^ (100 : ℤ)) (hx : lo ≤ x) (hx' : x ≤ hi) :
    In lo hi (nearestIn f24 x) :=
  near_in f24 (by norm_num) (by norm_num) (by norm_num [Format.jmin]) rlo rhi pos top hx hx'

theorem tiny : (2 : ℝ) ^ (-100 : ℤ) ≤ 1 / 1048576 := by
  have h : (2 : ℝ) ^ (-100 : ℤ) ≤ (2 : ℝ) ^ (-20 : ℤ) := zpow_le_zpow_right₀ (by norm_num) (by norm_num)
  have e : (2 : ℝ) ^ (-20 : ℤ) = 1 / 1048576 := by norm_num
  rw [e] at h; exact h

theorem huge : (3 : ℝ) ≤ (2 : ℝ) ^ (100 : ℤ) := by
  have h : (2 : ℝ) ^ (2 : ℤ) ≤ (2 : ℝ) ^ (100 : ℤ) := zpow_le_zpow_right₀ (by norm_num) (by norm_num)
  have e : (2 : ℝ) ^ (2 : ℤ) = 4 := by norm_num
  rw [e] at h; linarith

/-- The variance is `1/8` up to the tiny `eps`. -/
theorem variance_in (i : TileIndex [16,1]) :
    In (1 / 8) (129 / 1024) (OnExt.variance back 16 2048 start i) := by
  have nz : (2048 : ℝ) ≠ 0 := by norm_num
  have lit : nearestIn f24 (2048.0 : ℝ) = Ext.fin 2048 := by
    have h := near24 2048 0 (by norm_num) (by norm_num) (by norm_num) 2048.0 (by norm_num)
    rw [h]; norm_num
  have mean24 : nearestIn f24 ((256 : ℝ) / 2048) = Ext.fin (1 / 8) := by
    have h := near24 1 (-3) (by norm_num) (by norm_num) (by norm_num) ((256 : ℝ) / 2048) (by norm_num)
    rw [h]; norm_num
  have mean8 : nearestIn f8 ((1 : ℝ) / 8) = Ext.fin (1 / 8) :=
    near8 1 (-3) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  obtain ⟨e24, he24, l24, u24⟩ := in24 (x := (0.000001 : ℝ))
    (rep 24 (by norm_num) 1 (-20) (by norm_num) (1 / 1048576) (by norm_num))
    (rep 24 (by norm_num) 1 (-19) (by norm_num) (1 / 524288) (by norm_num))
    tiny (le_trans (by norm_num) huge) (by norm_num) (by norm_num)
  obtain ⟨e8, he8, l8, u8⟩ := in8 (x := e24)
    (rep 8 (by norm_num) 1 (-20) (by norm_num) (1 / 1048576) (by norm_num))
    (rep 8 (by norm_num) 1 (-19) (by norm_num) (1 / 524288) (by norm_num))
    tiny (le_trans (by norm_num) huge) l24 u24
  obtain ⟨v, hv, lv, uv⟩ := in8 (x := 1 / 8 + e8)
    (rep 8 (by norm_num) 1 (-3) (by norm_num) (1 / 8) (by norm_num))
    (rep 8 (by norm_num) 129 (-10) (by norm_num) (129 / 1024) (by norm_num))
    (le_trans tiny (by norm_num)) (le_trans (by norm_num) huge) (by linarith) (by linarith)
  obtain ⟨v', hv', lv', uv'⟩ := in8 (x := v)
    (rep 8 (by norm_num) 1 (-3) (by norm_num) (1 / 8) (by norm_num))
    (rep 8 (by norm_num) 129 (-10) (by norm_num) (129 / 1024) (by norm_num))
    (le_trans tiny (by norm_num)) (le_trans (by norm_num) huge) lv uv
  refine ⟨v', ?_, lv', uv'⟩
  simp only [OnExt.variance, sum_value, back_widen, back_literal_none, lit, back_div_none _ _ nz, mean24,
    back_store, mean8, he24, he8, back_add16s, hv, back_cast16, hv']

theorem rsqrt_bounds {v : ℝ} (lv : 1 / 8 ≤ v) (uv : v ≤ 129 / 1024) :
    5 / 2 ≤ 1 / Real.sqrt v ∧ 1 / Real.sqrt v ≤ 3 := by
  have up : Real.sqrt v ≤ 2 / 5 := by
    rw [Real.sqrt_le_iff]; constructor <;> norm_num; linarith
  have down : 1 / 3 ≤ Real.sqrt v := by
    rw [Real.le_sqrt' (by norm_num)]; norm_num; linarith
  have sp : 0 < Real.sqrt v := by linarith
  constructor
  · rw [le_div_iff₀ sp]; linarith
  · rw [div_le_iff₀ sp]; linarith

theorem big_reps : roundP 8 (5 / 2 : ℝ) = 5 / 2 ∧ roundP 8 (3 : ℝ) = 3 ∧
    roundP 24 (5 / 2 : ℝ) = 5 / 2 ∧ roundP 24 (3 : ℝ) = 3 :=
  ⟨rep 8 (by norm_num) 5 (-1) (by norm_num) _ (by norm_num),
   rep 8 (by norm_num) 3 0 (by norm_num) _ (by norm_num),
   rep 24 (by norm_num) 5 (-1) (by norm_num) _ (by norm_num),
   rep 24 (by norm_num) 3 0 (by norm_num) _ (by norm_num)⟩

theorem low : (2 : ℝ) ^ (-100 : ℤ) ≤ 5 / 2 := le_trans tiny (by norm_num)

theorem inverse_in (i : TileIndex [16,1]) :
    In (5 / 2) 3 (OnExt.inverse back 16 2048 start i) := by
  obtain ⟨v, hv, lv, uv⟩ := variance_in i
  obtain ⟨r8, r8', r24, r24'⟩ := big_reps
  have b := rsqrt_bounds lv uv
  obtain ⟨u, hu, lu, uu⟩ := in24 (x := 1 / Real.sqrt v) r24 r24' low huge b.1 b.2
  obtain ⟨u', hu', lu', uu'⟩ := in8 (x := u) r8 r8' low huge lu uu
  have h1 : ¬ v < 0 := by linarith
  have h2 : ¬ v = 0 := by intro h; rw [h] at lv; norm_num at lv
  refine ⟨u', ?_, lu', uu'⟩
  simp only [OnExt.inverse, hv, back_widen, back_rsqrt, h1, h2, if_false, hu, back_store, hu']

theorem result_in (i : TileIndex [16,2048]) :
    In (5 / 2) 3 (OnExt.result back 16 2048 start i) := by
  obtain ⟨u, hu, lu, uu⟩ := inverse_in (i.1,(0 : Fin 1),PUnit.unit)
  obtain ⟨r8, r8', -, -⟩ := big_reps
  obtain ⟨a, ha, la, ua⟩ := in8 (x := 1 * u) r8 r8' low huge (by linarith) (by linarith)
  obtain ⟨b, hb, lb, ub⟩ := in8 (x := a) r8 r8' low huge la ua
  obtain ⟨c, hc, lc, uc⟩ := in8 (x := 1 * b) r8 r8' low huge (by linarith) (by linarith)
  obtain ⟨d, hd, ld, ud⟩ := in8 (x := c) r8 r8' low huge lc uc
  refine ⟨d, ?_, ld, ud⟩
  simp only [OnExt.result, OnExt.normalized, input_value, hu, back_mul16s, ha, back_cast16, hb, read_w,
    back_load, one24, back_store, one8, back_mul16n, hc, hd]

/-! ### Assembly -/

theorem original_source : Kernels.original = source Bool.false := by rfl
theorem candidate_source : Kernels.candidate = source Bool.true := by rfl

def left : State Ext := (Generic.execution back Bool.false 16 2048 2048.0 start).val
def right : State Ext := (OnExt.execution back supported 16 2048 start).val

theorem left_cell : left.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1) := by
  have h := Generic.output_cell back Bool.false 16 2048 2048.0 start (⟨0, by decide⟩,⟨0, by decide⟩,PUnit.unit)
  simp only [offset, Nat.zero_mul, Nat.zero_add, original_value] at h
  unfold left
  exact h

theorem right_cell : ∃ y : ℝ, right.mem "out" 0 = Cell.mk .bf16 (Ext.fin y) ∧ 5 / 2 ≤ y := by
  obtain ⟨y, hy, ly, -⟩ := result_in (⟨0, by decide⟩,⟨0, by decide⟩,PUnit.unit)
  have h := OnExt.output_zero back supported 16 2048 start (by decide) (by decide)
  rw [hy] at h
  refine ⟨y, ?_, ly⟩
  unfold right
  exact h

theorem safe_left : ScheduleSafe bounds [job Kernels.original N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.original.surfaceBody start
  rw [original_source]
  exact Generic.safe back Bool.false 16 2048 2048.0 bounds (by rw [x_bound]) (by rw [w_bound]; decide)
    (by rw [y_bound]) start

theorem safe_right : ScheduleSafe bounds [job Kernels.candidate N plans] start := by
  rw [scheduleSafe_singleton]
  show Safety.traceSafeList back bounds Kernels.candidate.surfaceBody start
  rw [candidate_source]
  exact OnExt.safe back supported 16 2048 bounds (by rw [x_bound]) (by rw [w_bound]; decide)
    (by rw [y_bound]) start

theorem run_left : runSchedule [job Kernels.original N plans] start = some left := by
  rw [runSchedule_singleton]
  show run back Kernels.original.surfaceBody start = some left
  rw [original_source]
  exact (Generic.execution back Bool.false 16 2048 2048.0 start).property

theorem run_right : runSchedule [job Kernels.candidate N plans] start = some right := by
  rw [runSchedule_singleton]
  show run back Kernels.candidate.surfaceBody start = some right
  rw [candidate_source]
  exact (OnExt.execution back supported 16 2048 start).property

theorem observed_ne (a b : State Ext) (y : ℝ)
    (hl : a.mem "out" 0 = Cell.mk .bf16 (Ext.fin 1))
    (hr : b.mem "out" 0 = Cell.mk .bf16 (Ext.fin y)) (big : 5 / 2 ≤ y) :
    outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) a ≠
      outputCell pair.io vals ⟨0, by decide⟩ (⟨0, by decide⟩, PUnit.unit) b := by
  show mapCell id (a.mem "out" 0) ≠ mapCell id (b.mem "out" 0)
  rw [hl, hr]
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  linarith

theorem inequivalent : pair.Inequivalent := by
  refine pair.inequivalentFor_of_single Kernels.original Kernels.candidate (fun _ => rfl) (fun _ => rfl) ?_
  obtain ⟨y, hy, big⟩ := right_cell
  exact ⟨N, nearestExactSingle_admitsTable, plans, vals, trivial, standard_inputs, bounds, start, left, right,
    in_bounds, input_cells, safe_left, safe_right, run_left, run_right,
    ⟨0, by decide⟩, (⟨0, by decide⟩, PUnit.unit), trivial,
    observed_ne left right y left_cell hy big⟩

end
end VeriTile.Bench.BugDetection.rmsnorm_no_upcast.Rounded
