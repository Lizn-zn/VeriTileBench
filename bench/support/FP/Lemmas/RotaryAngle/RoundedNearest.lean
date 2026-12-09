import Mathlib.Analysis.Real.Pi.Bounds
import bench.support.FP.Rounded.Single
import VeriTile.Triton.DSL.PythonConstants
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.RotaryPair.Execution
import bench.support.FP.DenseTile
import bench.support.FP.SiluExpansion
import bench.support.FP.Lemmas.RotaryPair.WitnessWords
import bench.support.FP.Lemmas.RotaryPair.Output
import bench.support.FP.Lemmas.RotaryPair.Safety
import bench.support.FP.Lemmas.RotaryPair.Source
import Mathlib.Analysis.Complex.Trigonometric
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Linarith
import VeriTile.Triton.Float.ScalarOps
import VeriTile.Meta.StatementAudit
import bench.support.FP.Lemmas.RotaryPair.RoundedGeneric
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.RotaryAngle.AngleExecution
import bench.support.FP.Lemmas.RotaryAngle.AngleOutput
import bench.support.FP.Lemmas.RotaryAngle.AngleSafety
import bench.support.FP.Lemmas.RotaryAngle.AngleSource
import bench.support.FP.Lemmas.RotaryAngle.RoundedGeneric
set_option autoImplicit false
/-! RoPE in the backend that keeps fp32 arithmetic exact and rounds everything
else to nearest, on an input with a single one. The output in the cell of the
one is the bf16 rounding of the cosine of its angle. Shared by the RoPE
precision counterexamples: each shows that rounding the angle moves it across,
or along, an odd multiple of `π/2`, where the cosine is tiny and its value is
pinned down by `x - x³/4 < sin x < x`. -/
namespace VeriTile.Triton.FP.RotaryPair.Nearest
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

abbrev f8 : Bench.RoundedExt.Format := ⟨8, 127, -134⟩
abbrev f11 : Bench.RoundedExt.Format := ⟨11, 15, -25⟩
abbrev f24 : Bench.RoundedExt.Format := ⟨24, 127, -150⟩
abbrev f53 : Bench.RoundedExt.Format := ⟨53, 1023, -1075⟩

/-! ### Rounding -/

theorem rep (p : ℕ) (hp : 1 ≤ p) (z k : ℤ) (hz : |z| ≤ 2 ^ p) (x : ℝ)
    (e : (z : ℝ) * (2 : ℝ) ^ k = x) : roundP p x = x := by
  subst e; exact roundP_of_int_mul hp z k hz

theorem near_rep (f : Bench.RoundedExt.Format) (hp : 1 ≤ f.prec) (z k : ℤ) (hz : |z| ≤ 2 ^ f.prec) (hk : f.jmin ≤ k)
    (x : ℝ) (e : (z : ℝ) * (2 : ℝ) ^ k = x) (hi : |x| < (2 : ℝ) ^ (f.emax + 1)) :
    nearestIn f x = Ext.fin x := by
  subst e
  exact nearestIn_rep f hp z k hz hk hi

/-- The value of a rounding in a known binade. -/
theorem roundP_eval (p : ℕ) (x : ℝ) (e k : ℤ) (hk : e - ((p : ℤ) - 1) = k)
    (h1 : (2 : ℝ) ^ e ≤ x) (h2 : x < (2 : ℝ) ^ (e + 1)) (m : ℤ) (hm : rne (x / (2 : ℝ) ^ k) = m) :
    roundP p x = (m : ℝ) * (2 : ℝ) ^ k := by
  have pos : 0 < x := lt_of_lt_of_le (two_zpow_pos e) h1
  have lg : Int.log 2 |x| = e := by
    rw [abs_of_pos pos]
    apply le_antisymm
    · have : Int.log 2 x < e + 1 := by
        rw [← Int.lt_zpow_iff_log_lt (by norm_num) pos]; exact h2
      omega
    · rw [← Int.zpow_le_iff_le_log (by norm_num) pos]; exact h1
  unfold roundP lastBit
  rw [lg, hk, hm]

theorem round_const {p : ℕ} (hp : 1 ≤ p) {a b x T : ℝ} (ha : roundP p a = T) (hb : roundP p b = T)
    (h1 : a ≤ x) (h2 : x ≤ b) : roundP p x = T := by
  apply le_antisymm
  · have := roundP_mono (p := p) hp h2; rwa [hb] at this
  · have := roundP_mono (p := p) hp h1; rwa [ha] at this

/-- A value of moderate magnitude is rounded to the format's precision. -/
theorem nearestIn_mid' (f : Bench.RoundedExt.Format) (x : ℝ) (lo : (2 : ℝ) ^ (-10 : ℤ) ≤ |x|) (hi : |x| ≤ (2 : ℝ) ^ (10 : ℤ))
    (he : 11 ≤ f.emax) (hj : f.jmin + f.prec ≤ -9) : nearestIn f x = .fin (roundP f.prec x) := by
  have pos : 0 < |x| := lt_of_lt_of_le (two_zpow_pos _) lo
  have lg : (-10 : ℤ) ≤ Int.log 2 |x| := by
    rw [← Int.zpow_le_iff_le_log (by norm_num) pos]; exact lo
  have q : roundQ f.prec f.jmin x = roundP f.prec x :=
    roundQ_eq_roundP (by unfold lastBit; omega)
  have lt : |roundP f.prec x| < (2 : ℝ) ^ (f.emax + 1) := by
    have h := abs_roundP_le (p := f.prec) x
    have big : (2 : ℝ) ^ (11 : ℤ) < (2 : ℝ) ^ (f.emax + 1) :=
      zpow_lt_zpow_right₀ (by norm_num) (by omega)
    have two : (2 : ℝ) * (2 : ℝ) ^ (10 : ℤ) = (2 : ℝ) ^ (11 : ℤ) := by norm_num
    linarith
  simp only [nearestIn, q, lt, if_true]

/-- Two bounds of one sign that bf16 and fp32 both represent. -/
structure Span (lo hi : ℝ) : Prop where
  lo8 : roundP 8 lo = lo
  hi8 : roundP 8 hi = hi
  lo24 : roundP 24 lo = lo
  hi24 : roundP 24 hi = hi
  sign : (0 < lo ∧ (2 : ℝ) ^ (-100 : ℤ) ≤ lo ∧ hi ≤ (2 : ℝ) ^ (100 : ℤ)) ∨
    (hi < 0 ∧ hi ≤ -(2 : ℝ) ^ (-100 : ℤ) ∧ -(2 : ℝ) ^ (100 : ℤ) ≤ lo)

theorem Span.mag {lo hi x : ℝ} (sp : Span lo hi) (h1 : lo ≤ x) (h2 : x ≤ hi) :
    (2 : ℝ) ^ (-100 : ℤ) ≤ |x| ∧ |x| ≤ (2 : ℝ) ^ (100 : ℤ) := by
  have t := two_zpow_pos (-100)
  rcases sp.sign with ⟨p, a, b⟩ | ⟨n, a, b⟩
  · rw [abs_of_pos (by linarith)]; exact ⟨by linarith, by linarith⟩
  · rw [abs_of_neg (by linarith)]; exact ⟨by linarith, by linarith⟩

theorem Span.in8 {lo hi x : ℝ} (sp : Span lo hi) (h1 : lo ≤ x) (h2 : x ≤ hi) :
    In lo hi (nearestIn f8 x) := by
  have m := sp.mag h1 h2
  refine ⟨roundP 8 x, nearestIn_mid f8 x m.1 m.2 (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin]), ?_, ?_⟩
  · have := roundP_mono (p := 8) (by norm_num) h1; rwa [sp.lo8] at this
  · have := roundP_mono (p := 8) (by norm_num) h2; rwa [sp.hi8] at this

theorem Span.in24 {lo hi x : ℝ} (sp : Span lo hi) (h1 : lo ≤ x) (h2 : x ≤ hi) :
    In lo hi (nearestIn f24 x) := by
  have m := sp.mag h1 h2
  refine ⟨roundP 24 x, nearestIn_mid f24 x m.1 m.2 (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin]), ?_, ?_⟩
  · have := roundP_mono (p := 24) (by norm_num) h1; rwa [sp.lo24] at this
  · have := roundP_mono (p := 24) (by norm_num) h2; rwa [sp.hi24] at this

/-- A value of magnitude at most one rounds to a finite value of magnitude at
most one. -/
theorem near_unit (f : Bench.RoundedExt.Format) (hp : 1 ≤ f.prec) (ht : f.tinyExp + 2 ≤ f.emax) (he : 0 ≤ f.emax)
    (hj : f.jmin ≤ 0) (x : ℝ) (hx : |x| ≤ 1) : ∃ y, nearestIn f x = .fin y ∧ |y| ≤ 1 := by
  have one : (1 : ℝ) ≤ (2 : ℝ) ^ f.emax := one_le_zpow₀ (by norm_num) he
  obtain ⟨y, hy⟩ := nearestIn_finite f hp ht x (hx.trans one)
  refine ⟨y, hy, ?_⟩
  obtain ⟨e, -⟩ := nearestIn_fin hy
  have b := abs_le.mp hx
  have r1 : roundQ f.prec f.jmin 1 = 1 := by
    have h := roundQ_of_int_mul (p := f.prec) hp f.jmin 1 0 (by
      rw [abs_one]; exact one_le_pow₀ (by norm_num)) hj
    simpa using h
  have rm : roundQ f.prec f.jmin (-1) = -1 := by rw [roundQ_neg, r1]
  have up := roundQ_mono (p := f.prec) hp f.jmin b.2
  have down := roundQ_mono (p := f.prec) hp f.jmin b.1
  rw [r1] at up; rw [rm] at down
  rw [e, abs_le]; exact ⟨down, up⟩

theorem one8 : nearestIn f8 1 = Ext.fin 1 :=
  near_rep f8 (by norm_num) 1 0 (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin]) 1 (by norm_num) (by norm_num)

theorem zero8 : nearestIn f8 0 = Ext.fin 0 := nearestIn_zero f8

/-! ### The backend's operations -/

theorem lit64 (x : ℝ) : back.literal (some .fp64) .real x = nearestIn f53 x := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat]

theorem cast64 (s) (a : ℝ) : back.cast (some .fp64) s .real (.fin a) = nearestIn f53 a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat]

theorem mul64 (a b : ℝ) :
    back.binary (some .fp64) .real .mul (.fin a) (.fin b) = nearestIn f53 (a * b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.mul]

theorem div64 (a b : ℝ) (h : b ≠ 0) :
    back.binary (some .fp64) .real .div (.fin a) (.fin b) = nearestIn f53 (a / b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.div, h]

theorem pow64 (a b : ℝ) (h : 0 < a) :
    back.binary (some .fp64) .real .pow (.fin a) (.fin b) = nearestIn f53 (a ^ b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.pow, h]

theorem nat32 (n : Nat) : back.fromNat (some .fp32) n = Ext.fin n := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith]

theorem cos32 (a : ℝ) : back.unary (some .fp32) .cos (.fin a) = nearestIn f24 (Real.cos a) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, unaryFin]

theorem sin32 (a : ℝ) : back.unary (some .fp32) .sin (.fin a) = nearestIn f24 (Real.sin a) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, unaryFin]

theorem neg_fin (p d) (a : ℝ) : back.unary p (.neg d) (.fin a) = Ext.fin (-a) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Ext.neg]

theorem narrow8 (s) (a : ℝ) : back.cast (some .fp32) s .bf16 (.fin a) = nearestIn f8 a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat]

theorem mul8 (a b : ℝ) : back.binary none .bf16 .mul (.fin a) (.fin b) = nearestIn f8 (a * b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.mul]

theorem add8 (a b : ℝ) : back.binary none .bf16 .add (.fin a) (.fin b) = nearestIn f8 (a + b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith,
    format, nearest, kindFormat, binaryExact, Ext.add]

/-! ### The frequency -/

/-- The frequency of channel `n` as both kernels compute it, in fp64. -/
def core (n : Nat) : Ext :=
  let p := some ComputeDType.fp64
  back.cast (some .fp32) .real .real (back.binary p .real .pow (back.literal p .real 10000.0)
    (back.binary p .real .div
      (back.binary p .real .mul (back.literal p .real (-2.0))
        (back.cast p .real .real (back.fromNat (some .fp32) n)))
      (back.literal p .real 128.0)))

theorem rpow_bounds (n : ℕ) {lo hi : ℝ} (pos : 0 < lo)
    (hlo : lo ^ 64 * (10000 : ℝ) ^ n ≤ 1) (hhi : 1 ≤ hi ^ 64 * (10000 : ℝ) ^ n) (hpos : 0 < hi) :
    lo ≤ (10000 : ℝ) ^ (-(n : ℝ) / 64) ∧ (10000 : ℝ) ^ (-(n : ℝ) / 64) ≤ hi := by
  set y : ℝ := (10000 : ℝ) ^ (-(n : ℝ) / 64) with hy
  have ypos : 0 < y := Real.rpow_pos_of_pos (by norm_num) _
  have tpos : (0 : ℝ) < (10000 : ℝ) ^ n := by positivity
  have y64 : y ^ 64 * (10000 : ℝ) ^ n = 1 := by
    have e : y ^ (64 : ℕ) = (10000 : ℝ) ^ (-(n : ℝ)) := by
      rw [hy, ← Real.rpow_natCast, ← Real.rpow_mul (by norm_num)]
      congr 1; push_cast; ring
    rw [e, Real.rpow_neg (by norm_num), Real.rpow_natCast]
    exact inv_mul_cancel₀ tpos.ne'
  constructor
  · by_contra h
    push_neg at h
    have : y ^ 64 < lo ^ 64 := pow_lt_pow_left₀ h ypos.le (by norm_num)
    nlinarith
  · by_contra h
    push_neg at h
    have : hi ^ 64 < y ^ 64 := pow_lt_pow_left₀ h hpos.le (by norm_num)
    nlinarith

theorem near53 (z k : ℤ) (hz : |z| ≤ 2 ^ 53) (hk : -1074 ≤ k) (x : ℝ)
    (e : (z : ℝ) * (2 : ℝ) ^ k = x) (hi : |x| ≤ 1048576) : nearestIn f53 x = Ext.fin x := by
  have large : (1048576 : ℝ) < (2 : ℝ) ^ (1024 : ℤ) := by
    have h : (2 : ℝ) ^ (20 : ℤ) < (2 : ℝ) ^ (1024 : ℤ) := zpow_lt_zpow_right₀ (by norm_num) (by norm_num)
    have e : (2 : ℝ) ^ (20 : ℤ) = 1048576 := by norm_num
    rw [e] at h; exact h
  exact near_rep f53 (by norm_num) z k hz (by simpa [Bench.RoundedExt.Format.jmin] using hk) x e
    (lt_of_le_of_lt hi (by simpa using large))

theorem core_in (n : ℕ) (hn : n < 64) {lo hi : ℝ} (rlo : roundP 53 lo = lo) (rhi : roundP 53 hi = hi)
    (small : (2 : ℝ) ^ (-100 : ℤ) ≤ lo) (pos : 0 < lo) (le : hi ≤ 1)
    (hlo : lo ^ 64 * (10000 : ℝ) ^ n ≤ 1) (hhi : 1 ≤ hi ^ 64 * (10000 : ℝ) ^ n) (hpos : 0 < hi) :
    In lo hi (core n) := by
  have nle : (n : ℝ) < 64 := by exact_mod_cast hn
  have n0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have nz : |(n : ℤ)| ≤ 64 := by rw [abs_of_nonneg (by positivity)]; omega
  have ten : nearestIn f53 (10000.0 : ℝ) = Ext.fin 10000 := by
    have h := near53 10000 0 (by norm_num) (by norm_num) 10000 (by norm_num)
      (by rw [abs_of_pos (by norm_num)]; norm_num)
    rw [← h]; norm_num
  have two : nearestIn f53 (-2.0 : ℝ) = Ext.fin (-2) := by
    have h := near53 (-2) 0 (by norm_num) (by norm_num) (-2) (by norm_num)
      (by rw [abs_of_neg (by norm_num)]; norm_num)
    rw [← h]; norm_num
  have den : nearestIn f53 (128.0 : ℝ) = Ext.fin 128 := by
    have h := near53 128 0 (by norm_num) (by norm_num) 128 (by norm_num)
      (by rw [abs_of_pos (by norm_num)]; norm_num)
    rw [← h]; norm_num
  have nn : nearestIn f53 (n : ℝ) = Ext.fin n :=
    near53 n 0 (le_trans nz (by norm_num)) (by norm_num) n (by push_cast; ring)
      (by rw [abs_of_nonneg n0]; linarith)
  have prod : nearestIn f53 (-2 * (n : ℝ)) = Ext.fin (-2 * (n : ℝ)) :=
    near53 (-2 * n) 0 (by rw [abs_mul]; norm_num; omega) (by norm_num) _ (by push_cast; ring)
      (by rw [abs_mul, abs_of_nonneg n0]; norm_num; linarith)
  have quot : nearestIn f53 (-2 * (n : ℝ) / 128) = Ext.fin (-(n : ℝ) / 64) := by
    have h := near53 (-n) (-6) (by rw [abs_neg]; exact le_trans nz (by norm_num)) (by norm_num)
      (-2 * (n : ℝ) / 128) (by push_cast; norm_num; ring)
      (by rw [abs_div, abs_mul, abs_of_nonneg n0]; norm_num; linarith)
    rw [h]; congr 1; ring
  have b := rpow_bounds n pos hlo hhi hpos
  obtain ⟨f, hf, l, u⟩ := near_in f53 (by norm_num) (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin]) rlo rhi small
    (le.trans (one_le_zpow₀ (by norm_num) (by norm_num))) b.1 b.2
  refine ⟨f, ?_, l, u⟩
  have d128 : (128 : ℝ) ≠ 0 := by norm_num
  have p10 : (0 : ℝ) < 10000 := by norm_num
  simp only [core, lit64, ten, two, den, nat32, cast64, nn, mul64, prod, div64 _ _ d128, quot,
    pow64 _ _ p10, hf, back_widen]

/-! ### Cosine next to an odd multiple of `π/2` -/

/-- Just below `π/2 + 2πj` the cosine is the small positive distance. -/
theorem cos_before (θ : ℝ) (j : ℕ) (wl wh : ℝ) (pos : 0 < wl) (le : wh ≤ 1)
    (hl : wl ≤ Real.pi / 2 + j * (2 * Real.pi) - θ) (hh : Real.pi / 2 + j * (2 * Real.pi) - θ ≤ wh) :
    wl - wh ^ 3 / 4 ≤ Real.cos θ ∧ Real.cos θ ≤ wh := by
  set w := Real.pi / 2 + j * (2 * Real.pi) - θ with hw
  have wpos : 0 < w := by linarith
  have e : Real.sin w = Real.cos θ := by
    have h : Real.sin (-w) = -Real.cos θ := by
      have : -w = θ - Real.pi / 2 - j * (2 * Real.pi) := by rw [hw]; ring
      rw [this, Real.sin_sub_nat_mul_two_pi, Real.sin_sub_pi_div_two]
    rw [Real.sin_neg] at h; linarith
  have up := Real.sin_lt wpos
  have down := Real.sin_gt_sub_cube wpos (by linarith)
  have cube : w ^ 3 ≤ wh ^ 3 := pow_le_pow_left₀ wpos.le hh 3
  rw [← e]; constructor <;> linarith

/-- Just above `π/2 + 2πj` the cosine is minus the small distance. -/
theorem cos_after (θ : ℝ) (j : ℕ) (ul uh : ℝ) (pos : 0 < ul) (le : uh ≤ 1)
    (hl : ul ≤ θ - Real.pi / 2 - j * (2 * Real.pi)) (hh : θ - Real.pi / 2 - j * (2 * Real.pi) ≤ uh) :
    -uh ≤ Real.cos θ ∧ Real.cos θ ≤ -(ul - uh ^ 3 / 4) := by
  set u := θ - Real.pi / 2 - j * (2 * Real.pi) with hu
  have upos : 0 < u := by linarith
  have e : Real.sin u = -Real.cos θ := by
    rw [hu, Real.sin_sub_nat_mul_two_pi, Real.sin_sub_pi_div_two]
  have up := Real.sin_lt upos
  have down := Real.sin_gt_sub_cube upos (by linarith)
  have cube : u ^ 3 ≤ uh ^ 3 := pow_le_pow_left₀ upos.le hh 3
  constructor <;> linarith

/-! ### The input with a single one -/

/-- The bf16 buffer that is one in cell `k` and zero elsewhere. -/
def spike (k : Nat) : State Ext where
  mem := fun _ n => Cell.mk .bf16 (Ext.fin (if n = k then 1 else 0))
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

theorem input_hit (k r j : Nat) (h : r * 128 + j = k) : Generic.inputAt (spike k) r j = Ext.fin 1 := by
  simp [Generic.inputAt, spike, Cell.read, h]

theorem input_miss (k r j : Nat) (h : r * 128 + j ≠ k) : Generic.inputAt (spike k) r j = Ext.fin 0 := by
  simp [Generic.inputAt, spike, Cell.read, h]

/-- The cell of the one, in the kernels that work in bf16: the bf16 cosine. -/
theorem angle_cell (v : RotaryAngle.Variant) (seq : Nat) (s : State Ext) (r j : Nat) (hj : j < 64) (θ : ℝ)
    (hθ : RotaryAngle.Generic.phase back v seq r j = Ext.fin θ)
    (hx : Generic.inputAt s r j = Ext.fin 1) (hz : Generic.inputAt s r (j + 64) = Ext.fin 0)
    {lo hi : ℝ} (sp : Span lo hi) (hc : lo ≤ Real.cos θ) (hc' : Real.cos θ ≤ hi) :
    In lo hi (RotaryAngle.Generic.scalarResult back v seq s r j) := by
  obtain ⟨c24, e24, l24, u24⟩ := sp.in24 hc hc'
  obtain ⟨c8, e8, l8, u8⟩ := sp.in8 l24 u24
  obtain ⟨a, ea, la, ua⟩ := sp.in8 (x := 1 * c8) (by linarith) (by linarith)
  obtain ⟨b, eb, lb, ub⟩ := sp.in8 (x := a + 0) (by linarith) (by linarith)
  obtain ⟨d, ed, ld, ud⟩ := sp.in8 lb ub
  obtain ⟨s24, es24, bs24⟩ := near_unit f24 (by norm_num) (by norm_num) (by norm_num)
    (by norm_num [Bench.RoundedExt.Format.jmin]) (Real.sin θ) (Real.abs_sin_le_one θ)
  obtain ⟨s8, es8, -⟩ := near_unit f8 (by norm_num) (by norm_num) (by norm_num)
    (by norm_num [Bench.RoundedExt.Format.jmin]) s24 bs24
  refine ⟨d, ?_, ld, ud⟩
  simp only [RotaryAngle.Generic.scalarResult, hθ, hx, hz, hj, if_true, cos32, sin32, e24, es24,
    back_store, e8, es8, back_cast16, one8, zero8, neg_fin, neg_zero, mul8, zero_mul, ea, add8, eb, ed]

/-- The same cell in the pair kernels: the bf16 reference and the kernel that
rounds the angle and then works in fp32. -/
theorem pair_cell (v : Variant) (hv : v = .reference ∨ v = .bfAngle) (seq : Nat) (s : State Ext)
    (r j : Nat) (hj : j < 64) (θ : ℝ)
    (hθ : Generic.phase back v seq r j = Ext.fin θ)
    (hx : Generic.inputAt s r j = Ext.fin 1) (hz : Generic.inputAt s r (j + 64) = Ext.fin 0)
    {lo hi : ℝ} (sp : Span lo hi) (hc : lo ≤ Real.cos θ) (hc' : Real.cos θ ≤ hi) :
    In lo hi (Generic.scalarResult back v seq s r j) := by
  have hw : j < 128 := by omega
  obtain ⟨c24, e24, l24, u24⟩ := sp.in24 hc hc'
  obtain ⟨s24, es24, bs24⟩ := near_unit f24 (by norm_num) (by norm_num) (by norm_num)
    (by norm_num [Bench.RoundedExt.Format.jmin]) (Real.sin θ) (Real.abs_sin_le_one θ)
  rcases hv with rfl | rfl
  · obtain ⟨c8, e8, l8, u8⟩ := sp.in8 l24 u24
    obtain ⟨a, ea, la, ua⟩ := sp.in8 (x := 1 * c8) (by linarith) (by linarith)
    obtain ⟨b, eb, lb, ub⟩ := sp.in8 (x := a + 0) (by linarith) (by linarith)
    obtain ⟨d, ed, ld, ud⟩ := sp.in8 lb ub
    obtain ⟨s8, es8, -⟩ := near_unit f8 (by norm_num) (by norm_num) (by norm_num)
      (by norm_num [Bench.RoundedExt.Format.jmin]) s24 bs24
    refine ⟨d, ?_, ld, ud⟩
    simp only [Generic.scalarResult, hθ, activeWidth, rotationHalf, rotateFirst, rotationPeer, hx, hz, hj, hw,
      decide_true, if_true, cos32, sin32, e24, es24,
      back_store, e8, es8, back_cast16, one8, zero8, neg_fin, neg_zero, mul8, zero_mul, ea, add8, eb, ed]
  · obtain ⟨d, ed, ld, ud⟩ := sp.in8 (x := 1 * c24 + 0) (by linarith) (by linarith)
    refine ⟨d, ?_, ld, ud⟩
    simp only [Generic.scalarResult, hθ, activeWidth, rotationHalf, rotateFirst, rotationPeer, hx, hz, hj, hw,
      decide_true, if_true, Bool.false_eq_true, if_false, cos32, sin32, e24, es24, back_widen, neg_fin,
      neg_zero, back_mul, zero_mul, back_add, back_store, ed]

/-- Reading the output cell at a given address. -/
theorem angle_out (v : RotaryAngle.Variant) (rows seq : Nat) (s : State Ext) (r : Fin rows) (c : Fin 128)
    (k : Nat) (hk : r.val * 128 + c.val = k) :
    (RotaryAngle.Generic.execution back v rows seq s).val.mem "out" k =
      Cell.mk .bf16 (RotaryAngle.Generic.scalarResult back v seq s r.val c.val) := by
  subst hk
  exact RotaryAngle.Generic.output_cell back v rows seq s (r, c, PUnit.unit)

theorem pair_out (v : Variant) (rows seq : Nat) (s : State Ext) (r : Fin rows) (c : Fin 128)
    (k : Nat) (hk : r.val * 128 + c.val = k) :
    (Generic.execution back v rows seq s).val.mem "out" k =
      Cell.mk .bf16 (Generic.scalarResult back v seq s r.val c.val) := by
  subst hk
  exact Generic.output_cell back v rows seq s (r, c, PUnit.unit)

/-- Values in disjoint spans differ. -/
theorem cells_ne {l1 h1 l2 h2 : ℝ} {a b : Ext} (ha : In l1 h1 a) (hb : In l2 h2 b)
    (sep : h1 < l2 ∨ h2 < l1) :
    mapCell id (Cell.mk .bf16 a) ≠ mapCell (α := Ext) id (Cell.mk .bf16 b) := by
  obtain ⟨x, rfl, lx, ux⟩ := ha
  obtain ⟨y, rfl, ly, uy⟩ := hb
  intro equal
  have values := congrArg (fun c : Cell Ext => c.read .bf16) equal
  simp only [mapCell, mapValue, id_eq, Cell.read] at values
  injection values with values
  rcases sep with s | s <;> linarith

end
end VeriTile.Triton.FP.RotaryPair.Nearest

