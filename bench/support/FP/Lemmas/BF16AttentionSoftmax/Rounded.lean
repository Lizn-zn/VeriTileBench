import bench.support.FP.Rounded.SingleRows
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
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.BiasAddmm.Rounded
import bench.support.FP.Lemmas.RotaryAngle.RoundedNearest
set_option autoImplicit false
/-! `attention_bf16_softmax` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. One query element is `68` and one key element is `1`, so that in row 1
of head 0 the two unmasked scores are `6` and `0`; the value at position 0 is
`1`. The weights before normalisation are `1` and `e ≈ 2^-8.66`. The original
normalises in fp32: the first probability is `1/(1+e) < 1 - 2^-9`, stored as at
most `255/256`. The candidate sums in bf16, where `1 + e` rounds to `1`, so its
first probability is exactly `1`. -/
namespace VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.BF16AttentionSoftmax (source)
open VeriTile.Triton.FP.BF16AttentionSoftmax.Ported
open VeriTile.Triton.FP.FiniteMaskAttention (OnExt.qValues OnExt.kValues OnExt.vValues OnExt.scale
  OnExt.scores OnExt.maskedScore OnExt.probabilities OnExt.resultValues OnExt.dotValues OnExt.keyHead)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-! ### Scalar rounding facts -/

alias rep := VeriTile.Triton.FP.RotaryPair.Nearest.rep

alias roundP_at := VeriTile.Bench.Lemmas.BiasAddmm.Rounded.roundP_at

/-- The scale `128^(-1/2)`. -/
def c : ℝ := (128 : ℝ) ^ (-1 / 2 : ℝ)

theorem c_pos : 0 < c := Real.rpow_pos_of_pos (by norm_num) _

theorem c_sq : c * c = 1 / 128 := by
  unfold c
  rw [← Real.rpow_add (by norm_num)]
  norm_num [Real.rpow_neg_one]

theorem c_lo : (361 : ℝ) / 4096 < c := by
  by_contra h
  push Not at h
  have := mul_le_mul h h c_pos.le (by norm_num : (0 : ℝ) ≤ 361 / 4096)
  rw [c_sq] at this
  norm_num at this

theorem c_hi : c < (363 : ℝ) / 4096 := by
  by_contra h
  push Not at h
  have := mul_le_mul h h (by norm_num : (0 : ℝ) ≤ 363 / 4096) c_pos.le
  rw [c_sq] at this
  norm_num at this

/-- The scale as a bf16 value. -/
theorem sigma : nearestIn f8 c = Ext.fin (181 / 2048) := by
  have lo := c_lo
  have hi := c_hi
  rw [nearestIn_mid f8 c (by rw [abs_of_pos c_pos]; norm_num; linarith)
    (by rw [abs_of_pos c_pos]; norm_num; linarith) (by norm_num) (by norm_num [Format.jmin])]
  have e : c / (2 : ℝ) ^ ((-4 : ℤ) - (((8 : ℕ) : ℤ) - 1)) = c * 2048 := by norm_num; ring
  have r := roundP_at (p := 8) (-4) (x := c) (by norm_num; linarith) (by norm_num; linarith) 181
    (rne_unique _ _ (Or.inl (by rw [e, abs_lt]; constructor <;> push_cast <;> linarith)))
  show Ext.fin (roundP 8 c) = _
  rw [r]; norm_num

theorem six : nearestIn f8 (68 * (181 / 2048)) = Ext.fin 6 := by
  rw [nearestIn_mid f8 _ (by rw [abs_of_pos (by norm_num)]; norm_num)
    (by rw [abs_of_pos (by norm_num)]; norm_num) (by norm_num) (by norm_num [Format.jmin])]
  have r := roundP_at (p := 8) 2 (x := (68 : ℝ) * (181 / 2048)) (by norm_num) (by norm_num) 192
    (rne_unique _ _ (Or.inl (by norm_num [abs_lt])))
  show Ext.fin (roundP 8 _) = _
  rw [r]; norm_num

theorem six8 : nearestIn f8 6 = Ext.fin 6 :=
  near8 3 1 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
theorem six24 : nearestIn f24 6 = Ext.fin 6 :=
  near24 3 1 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
theorem neg_six8 : nearestIn f8 (-6) = Ext.fin (-6) :=
  near8 (-3) 1 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
theorem big8 : nearestIn f8 68 = Ext.fin 68 :=
  near8 17 2 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
theorem big24 : nearestIn f24 68 = Ext.fin 68 :=
  near24 17 2 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

/-- The finite mask value `-(2 - 2^-7)·2^127`. -/
def mask : ℝ := -338953138925153547590470800371487866880.0

theorem mask24 : nearestIn f24 mask = Ext.fin mask :=
  near24 (-255) 120 (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [mask])

/-- The unnormalised weight of the smaller score: `2^(-6·log₂e)`. -/
def w : ℝ := (2 : ℝ) ^ ((-6 : ℝ) * 1.4426950408889634)

theorem two_rpow_neg (k : ℕ) : (2 : ℝ) ^ (-(k : ℝ)) = 1 / (2 : ℝ) ^ k := by
  rw [Real.rpow_neg (by norm_num), Real.rpow_natCast]; ring

theorem w_hi : w ≤ 3 / 1024 := by
  have mono : w ≤ (2 : ℝ) ^ (-8.5 : ℝ) :=
    Real.rpow_le_rpow_of_exponent_le (by norm_num) (by norm_num)
  have sq : ((2 : ℝ) ^ (-8.5 : ℝ)) ^ 2 = 1 / (2 : ℝ) ^ 17 := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num),
      show (-8.5 : ℝ) * ((2 : ℕ) : ℝ) = -((17 : ℕ) : ℝ) by norm_num, two_rpow_neg]
  have pos : 0 < (2 : ℝ) ^ (-8.5 : ℝ) := Real.rpow_pos_of_pos (by norm_num) _
  have : (2 : ℝ) ^ (-8.5 : ℝ) ≤ 3 / 1024 := by
    by_contra h
    push Not at h
    have big := pow_lt_pow_left₀ h (by norm_num) (by norm_num : (2 : ℕ) ≠ 0)
    rw [sq] at big
    norm_num at big
  linarith

theorem w_lo : 9 / 4096 ≤ w := by
  have mono : (2 : ℝ) ^ (-8.75 : ℝ) ≤ w :=
    Real.rpow_le_rpow_of_exponent_le (by norm_num) (by norm_num)
  have fourth : ((2 : ℝ) ^ (-8.75 : ℝ)) ^ 4 = 1 / (2 : ℝ) ^ 35 := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul (by norm_num),
      show (-8.75 : ℝ) * ((4 : ℕ) : ℝ) = -((35 : ℕ) : ℝ) by norm_num, two_rpow_neg]
  have pos : 0 < (2 : ℝ) ^ (-8.75 : ℝ) := Real.rpow_pos_of_pos (by norm_num) _
  have : (9 : ℝ) / 4096 ≤ (2 : ℝ) ^ (-8.75 : ℝ) := by
    by_contra h
    push Not at h
    have small := pow_lt_pow_left₀ h pos.le (by norm_num : (4 : ℕ) ≠ 0)
    rw [fourth] at small
    norm_num at small
  linarith

theorem lo24 : roundP 24 ((9 : ℝ) / 4096) = 9 / 4096 := rep 24 (by norm_num) 9 (-12) (by norm_num) _ (by norm_num)
theorem hi24 : roundP 24 ((3 : ℝ) / 1024) = 3 / 1024 := rep 24 (by norm_num) 3 (-10) (by norm_num) _ (by norm_num)
theorem lo8 : roundP 8 ((9 : ℝ) / 4096) = 9 / 4096 := rep 8 (by norm_num) 9 (-12) (by norm_num) _ (by norm_num)
theorem hi8 : roundP 8 ((3 : ℝ) / 1024) = 3 / 1024 := rep 8 (by norm_num) 3 (-10) (by norm_num) _ (by norm_num)

/-- Rounding to fp32 keeps a value in the window of the small weight. -/
theorem window24 {x : ℝ} (h1 : 9 / 4096 ≤ x) (h2 : x ≤ 3 / 1024) : In (9 / 4096) (3 / 1024) (nearestIn f24 x) :=
  near_in f24 (by norm_num) (by norm_num) (by norm_num [Format.jmin]) lo24 hi24 (by norm_num) (by norm_num) h1 h2

theorem window8 {x : ℝ} (h1 : 9 / 4096 ≤ x) (h2 : x ≤ 3 / 1024) : In (9 / 4096) (3 / 1024) (nearestIn f8 x) :=
  near_in f8 (by norm_num) (by norm_num) (by norm_num [Format.jmin]) lo8 hi8 (by norm_num) (by norm_num) h1 h2

/-- A positive value far below the fp32 range rounds to zero. -/
theorem tiny_zero {x : ℝ} (h0 : 0 < x) (h : x ≤ (2 : ℝ) ^ (-200 : ℤ)) : nearestIn f24 x = Ext.fin 0 := by
  have lg : Int.log 2 |x| < -199 := by
    rw [abs_of_pos h0, ← Int.lt_zpow_iff_log_lt (by norm_num) h0]
    have : (2 : ℝ) ^ (-200 : ℤ) < (2 : ℝ) ^ (-199 : ℤ) := zpow_lt_zpow_right₀ (by norm_num) (by norm_num)
    simpa using lt_of_le_of_lt h this
  have q : lastBitQ 24 f24.jmin x = -149 := by
    unfold lastBitQ lastBit
    rw [max_eq_right (by norm_num [Format.jmin]; omega)]
    norm_num [Format.jmin]
  have small : x / (2 : ℝ) ^ (-149 : ℤ) < 1 / 2 := by
    have e : x / (2 : ℝ) ^ (-149 : ℤ) = x * (2 : ℝ) ^ (149 : ℤ) := by
      rw [zpow_neg, div_inv_eq_mul]
    have b : x * (2 : ℝ) ^ (149 : ℤ) ≤ (2 : ℝ) ^ (-200 : ℤ) * (2 : ℝ) ^ (149 : ℤ) :=
      mul_le_mul_of_nonneg_right h (two_zpow_pos _).le
    have v : (2 : ℝ) ^ (-200 : ℤ) * (2 : ℝ) ^ (149 : ℤ) = (2 : ℝ) ^ (-51 : ℤ) := by
      rw [← zpow_add₀ (by norm_num)]; norm_num
    have t : (2 : ℝ) ^ (-51 : ℤ) < 1 / 2 := by
      have : (2 : ℝ) ^ (-51 : ℤ) < (2 : ℝ) ^ (-1 : ℤ) := zpow_lt_zpow_right₀ (by norm_num) (by norm_num)
      simpa using this
    rw [e]; exact lt_of_le_of_lt (b.trans v.le) t
  have nonneg : 0 ≤ x / (2 : ℝ) ^ (-149 : ℤ) := div_nonneg h0.le (two_zpow_pos _).le
  have r : rne (x / (2 : ℝ) ^ (-149 : ℤ)) = 0 :=
    rne_unique _ _ (Or.inl (by rw [abs_lt]; constructor <;> push_cast <;> linarith))
  have z : roundQ 24 f24.jmin x = 0 := by
    unfold roundQ; rw [q, r]; simp
  have lt : |roundQ f24.prec f24.jmin x| < (2 : ℝ) ^ (f24.emax + 1) := by
    show |roundQ 24 f24.jmin x| < _
    rw [z, abs_zero]; exact two_zpow_pos _
  simp only [nearestIn, lt, if_true]
  exact congrArg Ext.fin z

/-- Adding a value below `2^-8` to one leaves `1` in bf16. -/
theorem one_plus {y : ℝ} (h0 : 0 ≤ y) (h : y ≤ 3 / 1024) : nearestIn f8 (1 + y) = Ext.fin 1 := by
  rw [nearestIn_small f8 _ (by rw [abs_of_pos (by linarith)]; linarith)
    (by rw [abs_of_pos (by linarith)]; linarith) (by norm_num) (by norm_num [Format.jmin])]
  have r := roundP_unit (p := 8) (by norm_num) (x := 1 + y) (by linarith) (by linarith) 128
    (rne_unique _ _ (Or.inl (by rw [abs_lt]; constructor <;> push_cast <;> norm_num <;> linarith)))
  show Ext.fin (roundP 8 (1 + y)) = _
  rw [r]; norm_num

/-- `1/(1+e)` for `e` in the window is stored as at most `255/256`. -/
theorem below_one {e : ℝ} (h1 : 9 / 4096 ≤ e) (h2 : e ≤ 3 / 1024) :
    ∃ m : ℤ, 0 ≤ m ∧ m ≤ 255 ∧ nearestIn f8 (1 / (1 + e)) = Ext.fin ((m : ℝ) / 256) := by
  have pos : (0 : ℝ) < 1 + e := by linarith
  have lo : (1 : ℝ) / 2 ≤ 1 / (1 + e) := by
    rw [div_le_div_iff₀ (by norm_num) pos]; linarith
  have hi : 1 / (1 + e) ≤ 4096 / 4105 := by
    rw [div_le_div_iff₀ pos (by norm_num)]; linarith
  have lt : 1 / (1 + e) < 1 := by linarith
  have xpos : 0 < 1 / (1 + e) := by positivity
  have p8 : (2 : ℝ) ^ 8 = 256 := by norm_num
  have a := abs_le.mp (rne_abs_le (1 / (1 + e) * (2 : ℝ) ^ 8))
  rw [p8] at a
  refine ⟨rne (1 / (1 + e) * (2 : ℝ) ^ 8), ?_, ?_, ?_⟩
  · have : (0 : ℝ) < (rne (1 / (1 + e) * (2 : ℝ) ^ 8) : ℝ) := by rw [p8]; linarith [a.1]
    exact_mod_cast this.le
  · have : (rne (1 / (1 + e) * (2 : ℝ) ^ 8) : ℝ) < 256 := by rw [p8]; linarith [a.2]
    have : rne (1 / (1 + e) * (2 : ℝ) ^ 8) < 256 := by exact_mod_cast this
    omega
  · rw [nearestIn_small f8 _ (by rw [abs_of_pos xpos]; exact lo) (by rw [abs_of_pos xpos]; linarith)
      (by norm_num) (by norm_num [Format.jmin])]
    have r := roundP_half (p := 8) (by norm_num) lo lt _ rfl
    show Ext.fin (roundP 8 _) = _
    rw [r]; norm_num

/-! ### Backend operations used by the two kernels -/

theorem back_cast16s (s) (a : ℝ) : back.cast (some .fp32) s .bf16 (.fin a) = nearestIn f8 a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat]
theorem back_add_none (a b : ℝ) : back.binary none .real .add (.fin a) (.fin b) = nearestIn f24 (a + b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.add]
theorem back_sub16s (a b : ℝ) :
    back.binary (some .fp32) .bf16 .sub (.fin a) (.fin b) = nearestIn f8 (a + -b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.add, Ext.neg]
theorem back_sub_negInf16 (a : ℝ) : back.binary (some .fp32) .bf16 .sub .negInf (.fin a) = .negInf := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, binaryExact, Ext.add, Ext.neg]
theorem back_exp_fin (x : ℝ) :
    back.unary (some .fp32) .exp (.fin x) = nearestIn f24 ((2 : ℝ) ^ (x * 1.4426950408889634)) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, expOf, expSingle, format, Rounding.apply,
    nearestExactSingle, exactSingle, arith, nearest, kindFormat, Ext.mul]

/-! ### The backend bundle -/

theorem round_bf (k : Kind) (p : Option ComputeDType) (x : ℝ) :
    N.round k p .bf16 x = N.round k none .bf16 x := by
  have f : format p .bf16 = format none .bf16 := by
    rcases p with _ | c
    · rfl
    · cases c <;> rfl
  simp [N, nearestExactSingle, exactSingle, nearest, f]

theorem tree_bf (p : Option ComputeDType) {n : Nat} (term : Fin n → Ext)
    (t : FP.Equational.ReductionTree n) :
    treeSum N p .bf16 none term t = treeSum N none .bf16 none term t := by
  induction t with
  | input i => rfl
  | zero => exact round_bf none p 0
  | add l r ihl ihr =>
      simp only [treeSum, ihl, ihr]
      cases (treeSum N none .bf16 none term l).add (treeSum N none .bf16 none term r) <;>
        simp [Rounding.apply, round_bf none p]

theorem sum_typed (p : Option ComputeDType) {shape : TileShape} (ax : Fin shape.length) (keep : Bool)
    (a : Values Ext .bf16 shape) :
    back.reduceSumTyped p .bf16 ax keep a = some (sumBF ax keep a) := by
  show (some fun i => ofFloat .bf16 (treeSum N p .bf16 none
    (fun k => toFloat .bf16 (axisLanes shape ax keep a i k)) (plans.sums p shape ax keep i).tree)) = _
  simp only [tree_bf]
  rfl

theorem dot_ok : VeriTile.Triton.FP.FiniteMaskAttention.OnExt.DotSupport back dot :=
  fun p _ _ _ a b => dot_supported p a b

def bundle : Bundle := ⟨back, dot, dot_ok, fun p _ ax keep a => sum_typed p ax keep a⟩

/-! ### The witness -/

/-- Query element 128 (row 1, lane 0 of head 0) is `68`; the first key element
and the first value element are `1`; everything else is zero. -/
def start : State Ext where
  mem := fun q a =>
    if q = "q" then Cell.mk .bf16 (Ext.fin (if a = 128 then 68 else 0))
    else if q = "k" ∨ q = "v" then Cell.mk .bf16 (Ext.fin (if a = 0 then 1 else 0))
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

/-! ### Row 1 of head 0, for any sequence length `n + 2` -/

theorem q_row (n : Nat) (d : Fin 128) :
    OnExt.qValues start.mem (n+2) 128 0 (observationRow n,d,PUnit.unit) =
      Ext.fin (if d.val = 0 then 68 else 0) := by
  have e : ((0*(n+2)+1)*128+d.val = 128) ↔ d.val = 0 := by omega
  show Cell.read .bf16 (start.mem "q" ((0*(n+2)+1)*128+d.val)) = _
  simp [start, Cell.read, e]

theorem k_col (n : Nat) (j : Fin (n+2)) (d : Fin 128) :
    OnExt.kValues start.mem (n+2) 128 0 (d,j,PUnit.unit) =
      Ext.fin (if j.val = 0 ∧ d.val = 0 then 1 else 0) := by
  have e : ((0*(n+2)+j.val)*128+d.val = 0) ↔ (j.val = 0 ∧ d.val = 0) := by omega
  show Cell.read .bf16 (start.mem "k" ((0*(n+2)+j.val)*128+d.val)) = _
  simp [start, Cell.read, e]

theorem v_col (n : Nat) (t : Fin (n+2)) :
    OnExt.vValues start.mem (n+2) 128 0 (t,(0 : Fin 128),PUnit.unit) =
      Ext.fin (if t.val = 0 then 1 else 0) := by
  have e : ((0*(n+2)+t.val)*128+(0 : Fin 128).val = 0) ↔ t.val = 0 := by
    simp only [Fin.val_zero]; omega
  show Cell.read .bf16 (start.mem "v" ((0*(n+2)+t.val)*128+(0 : Fin 128).val)) = _
  simp [start, Cell.read, e]

theorem product (n : Nat) (j : Fin (n+2)) :
    dot (OnExt.qValues start.mem (n+2) 128 0) (OnExt.kValues start.mem (n+2) 128 0)
      (observationRow n,j,PUnit.unit) = Ext.fin (if j.val = 0 then 68 else 0) := by
  by_cases hj : j.val = 0
  · have h := dot_first (k := 127) (OnExt.qValues start.mem (n+2) 128 0) (OnExt.kValues start.mem (n+2) 128 0)
      (observationRow n) j (fun d => if d.val = 0 then 68 else 0)
      (fun d => if j.val = 0 ∧ d.val = 0 then 1 else 0) (q_row n) (k_col n j)
      (by simp only [hj, Fin.val_zero, true_and, ↓reduceIte, mul_one]; exact big24)
      (by intro u; simp)
    simp only [hj, Fin.val_zero, true_and, ↓reduceIte, mul_one] at h
    rw [if_pos hj]; exact h
  · rw [if_neg hj]
    exact dot_zero _ _ (observationRow n) j (fun d => if d.val = 0 then 68 else 0)
      (fun d => if j.val = 0 ∧ d.val = 0 then 1 else 0) (q_row n) (k_col n j) (by intro u; simp [hj])

theorem scale_value (ok) : OnExt.scale back dot ok = Ext.fin c := by
  simp only [OnExt.scale, back_literal, back_pow _ _ (show (0:ℝ) < 128 by norm_num), back_widen]
  rfl

/-- A raw product, scaled and stored as bf16. -/
theorem scaled_value (ok) (D R : ℝ) (hD : nearestIn f8 D = Ext.fin D)
    (hmul : nearestIn f8 (D * (181 / 2048)) = Ext.fin R) (hR : nearestIn f8 R = Ext.fin R) :
    back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .mul (back.cast none .fp32 .bf16 (Ext.fin D))
      (back.cast (some .fp32) .real .bf16 (OnExt.scale back dot ok))) = Ext.fin R := by
  rw [scale_value, back_cast16, hD, back_cast16s, sigma, back_mul16s, hmul, back_cast16, hR]

theorem scaled_big (ok) :
    back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .mul (back.cast none .fp32 .bf16 (Ext.fin 68))
      (back.cast (some .fp32) .real .bf16 (OnExt.scale back dot ok))) = Ext.fin 6 :=
  scaled_value ok 68 6 big8 six six8

theorem scaled_zero (ok) :
    back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .mul (back.cast none .fp32 .bf16 (Ext.fin 0))
      (back.cast (some .fp32) .real .bf16 (OnExt.scale back dot ok))) = Ext.fin 0 :=
  scaled_value ok 0 0 (nearestIn_zero _) (by rw [zero_mul]; exact nearestIn_zero _) (nearestIn_zero _)

/-! ### The original stores at most `255/256` -/

theorem original_score (n : Nat) (j : Fin (n+2)) :
    OnExt.scores back dot dot_ok Bool.false start.mem (n+2) 128 0 (observationRow n,j,PUnit.unit) =
      Ext.fin (if j.val = 0 then 6 else if j.val = 1 then 0 else mask) := by
  have pr := product n j
  have one : (observationRow n).val = 1 := rfl
  show (back.cast (some .fp32) .real .real
      (back.binary none .real .add (back.cast (some .fp32) .bf16 .real
        (back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .mul
          (back.cast none .fp32 .bf16 (dot (OnExt.qValues start.mem (n+2) 128 0)
            (OnExt.kValues start.mem (n+2) 128 0) (observationRow n,j,PUnit.unit)))
          (back.cast (some .fp32) .real .bf16 (OnExt.scale back dot dot_ok)))))
        (if observationRow n < j then back.literal (some .fp32) .real mask
         else back.literal (some .fp32) .real 0))) = _
  rw [pr]
  by_cases h0 : j.val = 0
  · have nb : ¬ observationRow n < j := by rw [Fin.lt_def, one, h0]; omega
    rw [if_pos h0, if_pos h0, if_neg nb, scaled_big, back_widen, back_literal, back_add_none, add_zero,
      six24, back_widen]
  · by_cases h1 : j.val = 1
    · have nb : ¬ observationRow n < j := by rw [Fin.lt_def, one, h1]; omega
      rw [if_neg h0, if_neg h0, if_pos h1, if_neg nb, scaled_zero, back_widen, back_literal, back_add_none,
        add_zero, nearestIn_zero, back_widen]
    · have b : observationRow n < j := by rw [Fin.lt_def, one]; omega
      rw [if_neg h0, if_neg h0, if_neg h1, if_pos b, scaled_zero, back_widen, back_literal, back_add_none,
        zero_add, mask24, back_widen]

theorem sum_two (n : Nat) (a b : ℝ) :
    (∑ k : Fin (n+2), if k.val = 0 then a else if k.val = 1 then b else 0) = a + b := by
  rw [Fin.sum_univ_succ, Fin.sum_univ_succ]
  simp

theorem mask_weight : nearestIn f24 ((2 : ℝ) ^ ((mask + -6) * 1.4426950408889634)) = Ext.fin 0 := by
  apply tiny_zero (Real.rpow_pos_of_pos (by norm_num) _)
  have mono : (2 : ℝ) ^ ((mask + -6) * 1.4426950408889634) ≤ (2 : ℝ) ^ (((-200 : ℤ) : ℝ)) :=
    Real.rpow_le_rpow_of_exponent_le (by norm_num) (by norm_num [mask])
  rwa [Real.rpow_intCast] at mono

/-! ### The candidate stores `1` -/

theorem candidate_score (n : Nat) (j : Fin (n+2)) :
    candidateScores bundle start.mem (n+2) 128 0 (observationRow n,j,PUnit.unit) =
      if j.val = 0 then Ext.fin 6 else if j.val = 1 then Ext.fin 0 else Ext.negInf := by
  have pr := product n j
  have one : (observationRow n).val = 1 := rfl
  show back.cast none .bf16 .bf16
      (if observationRow n < j then back.cast (some .fp32) .real .bf16 back.negInf
       else back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .mul
          (back.cast none .fp32 .bf16 (dot (OnExt.qValues start.mem (n+2) 128 0)
            (OnExt.kValues start.mem (n+2) 128 0) (observationRow n,j,PUnit.unit)))
          (back.cast (some .fp32) .real .bf16 (OnExt.scale back dot dot_ok)))) = _
  rw [pr]
  by_cases h0 : j.val = 0
  · have nb : ¬ observationRow n < j := by rw [Fin.lt_def, one, h0]; omega
    rw [if_pos h0, if_pos h0, if_neg nb, scaled_big, back_cast16, six8]
  · by_cases h1 : j.val = 1
    · have nb : ¬ observationRow n < j := by rw [Fin.lt_def, one, h1]; omega
      rw [if_neg h0, if_neg h0, if_pos h1, if_neg nb, scaled_zero, back_cast16, nearestIn_zero]
    · have b : observationRow n < j := by rw [Fin.lt_def, one]; omega
      rw [if_neg h0, if_neg h0, if_neg h1, if_pos b, back_negInf, back_cast_negInf, back_cast_negInf]

/-- Row 1 of the candidate's bf16 weights: `1`, a value in the window, zeros. -/
theorem candidate_exp (n : Nat) :
    ∃ y : ℝ, 9 / 4096 ≤ y ∧ y ≤ 3 / 1024 ∧ ∀ j : Fin (n+2),
      candidateExp bundle start.mem (n+2) 128 0 (observationRow n,j,PUnit.unit) =
        Ext.fin (if j.val = 0 then 1 else if j.val = 1 then y else 0) := by
  obtain ⟨e, he, e1, e2⟩ := window24 w_lo w_hi
  obtain ⟨y, hy, y1, y2⟩ := window8 e1 e2
  refine ⟨y, y1, y2, ?_⟩
  have maximum : back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
      (fun i => back.cast (some .fp32) .bf16 .real (candidateScores bundle start.mem (n+2) 128 0 i))
      (observationRow n,(0 : Fin 1),PUnit.unit) = Ext.fin 6 := by
    apply max_row_le (n := n+1)
    · show back.cast (some .fp32) .bf16 .real (candidateScores bundle start.mem (n+2) 128 0
        (observationRow n,(0 : Fin (n+2)),PUnit.unit)) = _
      rw [candidate_score]
      simp only [Fin.val_zero, ↓reduceIte, back_widen]
    · intro k
      show back.cast (some .fp32) .bf16 .real (candidateScores bundle start.mem (n+2) 128 0
          (observationRow n,k,PUnit.unit)) = Ext.negInf ∨
        ∃ y ≤ (6 : ℝ), back.cast (some .fp32) .bf16 .real (candidateScores bundle start.mem (n+2) 128 0
          (observationRow n,k,PUnit.unit)) = Ext.fin y
      rw [candidate_score]
      split_ifs
      · exact Or.inr ⟨6, le_rfl, back_widen _ _⟩
      · exact Or.inr ⟨0, by norm_num, back_widen _ _⟩
      · exact Or.inl (back_cast_negInf _ _ _)
  intro j
  show back.cast none .real .bf16 (back.unary (some .fp32) .exp (back.cast (some .fp32) .bf16 .real
    (back.cast none .bf16 .bf16 (back.binary (some .fp32) .bf16 .sub
      (candidateScores bundle start.mem (n+2) 128 0 (observationRow n,j,PUnit.unit))
      (back.cast none .real .bf16 (back.reduceMax (some .fp32) (shape := [n+2,n+2]) 1 Bool.true
        (fun i => back.cast (some .fp32) .bf16 .real (candidateScores bundle start.mem (n+2) 128 0 i))
        (observationRow n,(0 : Fin 1),PUnit.unit))))))) = _
  rw [maximum, back_cast16, six8, candidate_score]
  by_cases h0 : j.val = 0
  · rw [if_pos h0, if_pos h0, back_sub16s, add_neg_cancel, nearestIn_zero, back_cast16, nearestIn_zero,
      back_widen, back_exp_zero, back_cast16, one8]
  · by_cases h1 : j.val = 1
    · rw [if_neg h0, if_neg h0, if_pos h1, if_pos h1, back_sub16s, zero_add, neg_six8, back_cast16, neg_six8,
        back_widen, back_exp_fin]
      show back.cast none .real .bf16 (nearestIn f24 w) = _
      rw [he, back_cast16, hy]
    · rw [if_neg h0, if_neg h0, if_neg h1, if_neg h1, back_sub_negInf16, back_cast_negInf, back_cast_negInf,
        back_exp_negInf, back_cast16, nearestIn_zero]

theorem tree_cons {n : Nat} (term : Fin n → Ext) (i : Fin n) (l : List (Fin n)) :
    treeSum N none .bf16 none term (FP.Equational.ReductionTree.ofList (i :: l)) =
      N.apply none none .bf16 ((term i).add
        (treeSum N none .bf16 none term (FP.Equational.ReductionTree.ofList l))) := rfl

theorem tree_zeros {n : Nat} (term : Fin n → Ext) (l : List (Fin n)) (h : ∀ k ∈ l, term k = Ext.fin 0) :
    treeSum N none .bf16 none term (FP.Equational.ReductionTree.ofList l) = Ext.fin 0 := by
  induction l with
  | nil => simp only [FP.Equational.ReductionTree.ofList, List.foldr_nil, treeSum, bf16_zero]
  | cons i rest ih =>
    rw [tree_cons, ih fun k hk => h k (List.mem_cons_of_mem _ hk), h i (List.mem_cons_self ..)]
    show N.apply none none .bf16 (Ext.fin (0 + 0)) = _
    rw [bf16_apply, add_zero, nearestIn_zero]

/-- The bf16 sum of row 1 is `1`: the small weight is lost. -/
theorem candidate_total (n : Nat) :
    sumBF (shape := [n+2,n+2]) 1 Bool.true (candidateExp bundle start.mem (n+2) 128 0)
      (observationRow n,(0 : Fin 1),PUnit.unit) = Ext.fin 1 := by
  obtain ⟨y, y1, y2, row⟩ := candidate_exp n
  obtain ⟨z, hz, z1, z2⟩ := window8 y1 y2
  show treeSum N none .bf16 none
    (fun k : Fin (n+2) => candidateExp bundle start.mem (n+2) 128 0 (observationRow n,k,PUnit.unit))
    (FP.Equational.ReductionTree.ofList (List.finRange (n+2))) = _
  rw [List.finRange_succ, List.finRange_succ, List.map_cons, tree_cons, tree_cons, tree_zeros]
  · simp only [row, Fin.val_zero, Fin.val_succ, ↓reduceIte, Nat.zero_add, Nat.succ_ne_zero]
    show N.apply none none .bf16 ((Ext.fin 1).add (N.apply none none .bf16 (Ext.fin (y + 0)))) = _
    rw [bf16_apply, add_zero, hz]
    show N.apply none none .bf16 (Ext.fin (1 + z)) = _
    rw [bf16_apply]
    exact one_plus (by linarith) z2
  · intro k hk
    obtain ⟨u, hu, rfl⟩ := List.mem_map.mp hk
    obtain ⟨v, -, rfl⟩ := List.mem_map.mp hu
    show candidateExp bundle start.mem (n+2) 128 0 (observationRow n,v.succ.succ,PUnit.unit) = _
    rw [row]
    simp

theorem candidate_probability (n : Nat) :
    ∃ y : ℝ, ∀ t : Fin (n+2),
      candidateProbabilities bundle start.mem (n+2) 128 0 (observationRow n,t,PUnit.unit) =
        Ext.fin (if t.val = 0 then 1 else if t.val = 1 then y else 0) := by
  obtain ⟨y, y1, y2, row⟩ := candidate_exp n
  obtain ⟨z, hz, z1, z2⟩ := window8 y1 y2
  obtain ⟨u, hu, -, -⟩ := window8 z1 z2
  refine ⟨u, ?_⟩
  intro t
  show back.cast none .bf16 .bf16 (back.cast none .real .bf16 (back.binary (some .fp32) .real .div
    (back.cast (some .fp32) .bf16 .real (candidateExp bundle start.mem (n+2) 128 0 (observationRow n,t,PUnit.unit)))
    (back.cast (some .fp32) .bf16 .real (sumBF (shape := [n+2,n+2]) 1 Bool.true
      (candidateExp bundle start.mem (n+2) 128 0) (observationRow n,(0 : Fin 1),PUnit.unit))))) = _
  rw [candidate_total, row, back_widen, back_widen, back_div _ _ one_ne_zero, div_one, back_cast16]
  by_cases h0 : t.val = 0
  · rw [if_pos h0, if_pos h0, one8, back_cast16, one8]
  · by_cases h1 : t.val = 1
    · rw [if_neg h0, if_neg h0, if_pos h1, if_pos h1, hz, back_cast16, hu]
    · rw [if_neg h0, if_neg h0, if_neg h1, if_neg h1, nearestIn_zero, back_cast16, nearestIn_zero]

theorem candidate_result (n : Nat) :
    resultValues bundle Bool.true start.mem (n+2) 128 0 (observationRow n,firstLane,PUnit.unit) =
      Ext.fin 1 := by
  obtain ⟨y, row⟩ := candidate_probability n
  have h := dot_first (k := n+1) (candidateProbabilities bundle start.mem (n+2) 128 0)
    (OnExt.vValues start.mem (n+2) 128 0) (observationRow n) (0 : Fin 128)
    (fun t => if t.val = 0 then 1 else if t.val = 1 then y else 0)
    (fun t => if t.val = 0 then 1 else 0) row (v_col n)
    (by simp only [Fin.val_zero, ↓reduceIte, mul_one]; exact one24)
    (by intro u; simp)
  simp only [Fin.val_zero, ↓reduceIte, mul_one] at h
  show back.cast none .fp32 .bf16 (dot (candidateProbabilities bundle start.mem (n+2) 128 0)
    (OnExt.vValues start.mem (n+2) 128 0) (observationRow n,(0 : Fin 128),PUnit.unit)) = _
  rw [h, back_cast16, one8]

/-! ### Assembly -/

theorem positive : 0 < 254 + 2 := by decide

def left : State Ext := (execution bundle Bool.false 16 (254+2) 128 positive start).val
def right : State Ext := (execution bundle Bool.true 16 (254+2) 128 positive start).val

theorem cell_candidate (n : Nat) (pos : 0 < n + 2) :
    (execution bundle Bool.true 16 (n+2) 128 pos start).val.mem "out" 2048 = Cell.mk .bf16 (Ext.fin 1) :=
  (read_lane bundle Bool.true n pos start).trans (congrArg (Cell.mk .bf16) (candidate_result n))

theorem right_cell : right.mem "out" 2048 = Cell.mk .bf16 (Ext.fin 1) := by
  unfold right
  exact cell_candidate 254 positive

def spot : TileIndex [524288] := (⟨2048, by decide⟩, PUnit.unit)

end
end VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded

