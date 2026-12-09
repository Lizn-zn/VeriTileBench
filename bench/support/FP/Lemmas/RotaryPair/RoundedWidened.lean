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
import Mathlib.Analysis.Real.Pi.Bounds
import bench.support.FP.Rounded.Single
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
import bench.support.FP.Lemmas.RotaryAngle.RoundedNearest
set_option autoImplicit false
/-! The bf16 RoPE and its fp32-widened rewrite in the backend that keeps fp32
arithmetic exact and rounds everything else to nearest. Shared by the
`rope__sq*` counterexamples.

The input holds `225/512` in row 11, column 0, holds `-1` in its rotation peer
(column 64), and is zero elsewhere. Channel 0 has frequency exactly one, so the
angle of that cell is `11`, just past `7π/2`: `cos 11 ≈ 0.0044257` and
`sin 11 ≈ -0.9999902`. In bf16 these are `145/32768` and `-1`. The bf16 kernel
rounds the product `225/512 · 145/32768` to `255/131072`, and then
`255/131072 - 1` rounds to `-1`. The widened kernel sums `≈ -0.9980451` exactly
and rounds it once, to `-255/256`. -/
namespace VeriTile.Triton.FP.RotaryPair.Widened
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.RotaryPair.Nearest
open VeriTile.Triton.FP.RotaryPair (Variant direction activeWidth rotationHalf rotateFirst rotationPeer)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-- `225/512` in cell `1408` (row 11, column 0), `-1` in cell `1472` (its peer). -/
def wit : State Ext where
  mem := fun _ n => Cell.mk .bf16 (Ext.fin (if n = 1408 then 225 / 512 else if n = 1472 then -1 else 0))
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

theorem input_x : Generic.inputAt wit 11 0 = Ext.fin (225 / 512) := by
  simp [Generic.inputAt, wit, Cell.read]

theorem input_z : Generic.inputAt wit 11 64 = Ext.fin (-1) := by
  simp [Generic.inputAt, wit, Cell.read]

/-! ### The angle -/

theorem core_zero : core 0 = Ext.fin 1 := by
  have r1 : roundP 53 1 = 1 := rep 53 (by norm_num) 1 0 (by norm_num) 1 (by norm_num)
  obtain ⟨f, hf, l, u⟩ := core_in 0 (by norm_num) r1 r1 (by norm_num) (by norm_num) le_rfl
    (by norm_num) (by norm_num) (by norm_num)
  rw [hf, le_antisymm u l]

theorem phase_eleven (v : Variant) (hv : v = .reference ∨ v = .widened) (seq : Nat) (hseq : 11 % seq = 11) :
    Generic.phase back v seq 11 0 = Ext.fin 11 := by
  have e : Generic.frequency back v 0 = core 0 := by rcases hv with rfl | rfl <;> rfl
  have p : (((11 % seq + direction v : ℕ) : ℝ)) = 11 := by
    rcases hv with rfl | rfl <;> simp [direction, hseq]
  rcases hv with rfl | rfl <;>
    simp only [Generic.phase, e, core_zero, nat32, back_widen, back_mul, p, mul_one]

/-! ### `cos 11` and `sin 11` -/

/-- `11` lies `t = 11 - 7π/2 ≈ 0.0044257` past `7π/2`. -/
def t : ℝ := 11 - 7 / 2 * Real.pi

def TL : ℝ := 11 - 7 / 2 * 3.14159265358979323847
def TH : ℝ := 11 - 7 / 2 * 3.14159265358979323846

theorem t_lo : TL ≤ t := by
  have := Real.pi_lt_d20; unfold TL t; linarith
theorem t_hi : t ≤ TH := by
  have := Real.pi_gt_d20; unfold TH t; linarith
theorem t_pos : 0 < t := lt_of_lt_of_le (by norm_num [TL]) t_lo

theorem eleven : (11 : ℝ) = t + Real.pi / 2 + Real.pi + 2 * Real.pi := by unfold t; ring

theorem cos_eleven : Real.cos 11 = Real.sin t := by
  rw [eleven, Real.cos_add_two_pi, Real.cos_add_pi, Real.cos_add_pi_div_two, neg_neg]

theorem sin_eleven : Real.sin 11 = -Real.cos t := by
  rw [eleven, Real.sin_add_two_pi, Real.sin_add_pi, Real.sin_add_pi_div_two]

def cL : ℝ := 9504098 / 2147483648
def cH : ℝ := 9504146 / 2147483648
def sL : ℝ := -16777052 / 16777216
def sH : ℝ := -16777051 / 16777216

theorem cos_bounds : cL ≤ Real.cos 11 ∧ Real.cos 11 ≤ cH := by
  rw [cos_eleven]
  have up := Real.sin_lt t_pos
  have down := Real.sin_gt_sub_cube t_pos (le_trans t_hi (by norm_num [TH]))
  have cube : t ^ 3 ≤ TH ^ 3 := pow_le_pow_left₀ t_pos.le t_hi 3
  have l := t_lo; have h := t_hi
  constructor
  · have : cL ≤ TL - TH ^ 3 / 4 := by norm_num [cL, TL, TH]
    linarith
  · have : TH ≤ cH := by norm_num [cH, TH]
    linarith

theorem sin_bounds : sL ≤ Real.sin 11 ∧ Real.sin 11 ≤ sH := by
  rw [sin_eleven]
  have small : |t| ≤ 1 := by rw [abs_of_pos t_pos]; exact le_trans t_hi (by norm_num [TH])
  have b := abs_le.mp (Real.cos_bound small)
  rw [abs_of_pos t_pos] at b
  have sq1 : TL ^ 2 ≤ t ^ 2 := pow_le_pow_left₀ (by norm_num [TL]) t_lo 2
  have sq2 : t ^ 2 ≤ TH ^ 2 := pow_le_pow_left₀ t_pos.le t_hi 2
  have q4 : t ^ 4 ≤ TH ^ 4 := pow_le_pow_left₀ t_pos.le t_hi 4
  constructor
  · have : sL ≤ -(1 - TL ^ 2 / 2 + TH ^ 4 * (5 / 96)) := by norm_num [sL, TL, TH]
    nlinarith
  · have : -(1 - TH ^ 2 / 2 - TH ^ 4 * (5 / 96)) ≤ sH := by norm_num [sH, TL, TH]
    nlinarith

/-! ### Roundings -/

theorem cos24 : In cL cH (nearestIn f24 (Real.cos 11)) :=
  near_in f24 (by norm_num) (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin])
    (rep 24 (by norm_num) 9504098 (-31) (by norm_num) cL (by norm_num [cL]))
    (rep 24 (by norm_num) 9504146 (-31) (by norm_num) cH (by norm_num [cH]))
    (by norm_num [cL]) (by norm_num [cH]) cos_bounds.1 cos_bounds.2

theorem sin24 : In sL sH (nearestIn f24 (Real.sin 11)) := by
  have rl : roundP 24 sL = sL := rep 24 (by norm_num) (-16777052) (-24) (by norm_num) sL (by norm_num [sL])
  have rh : roundP 24 sH = sH := rep 24 (by norm_num) (-16777051) (-24) (by norm_num) sH (by norm_num [sH])
  obtain ⟨l, h⟩ := sin_bounds
  refine ⟨roundP 24 (Real.sin 11), nearestIn_mid f24 _ ?_ ?_ (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin]),
    ?_, ?_⟩
  · rw [abs_of_neg (by linarith [show sH < 0 by norm_num [sH]])]; norm_num [sH] at h ⊢; linarith
  · rw [abs_of_neg (by linarith [show sH < 0 by norm_num [sH]])]; norm_num [sL] at l ⊢; linarith
  · have := roundP_mono (p := 24) (by norm_num) l; rwa [rl] at this
  · have := roundP_mono (p := 24) (by norm_num) h; rwa [rh] at this

theorem cos8 {c : ℝ} (l : cL ≤ c) (h : c ≤ cH) : nearestIn f8 c = Ext.fin (145 / 32768) := by
  have ea : roundP 8 cL = 145 / 32768 := by
    have e := roundP_eval 8 cL (-8) (-15) (by norm_num) (by norm_num [cL]) (by norm_num [cL]) 145
      (rne_unique _ _ (Or.inl (by rw [abs_lt]; constructor <;> norm_num [cL])))
    rw [e]; norm_num
  have eb : roundP 8 cH = 145 / 32768 := by
    have e := roundP_eval 8 cH (-8) (-15) (by norm_num) (by norm_num [cH]) (by norm_num [cH]) 145
      (rne_unique _ _ (Or.inl (by rw [abs_lt]; constructor <;> norm_num [cH])))
    rw [e]; norm_num
  have l' : (0 : ℝ) < c := lt_of_lt_of_le (by norm_num [cL]) l
  rw [nearestIn_mid f8 _ (by rw [abs_of_pos l']; norm_num [cL] at l ⊢; linarith)
    (by rw [abs_of_pos l']; norm_num [cH] at h ⊢; linarith) (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin]),
    round_const (by norm_num) ea eb l h]

/-- A negative value whose magnitude rounds to `m · 2^-8` in `[1/2, 1]`. -/
theorem neg8 {x a b : ℝ} (m : ℤ) (la : (1 / 2 : ℝ) ≤ a) (bb : b < 1) (l : a ≤ -x) (h : -x ≤ b)
    (ea : |(m : ℝ) - a * 256| < 1 / 2) (eb : |(m : ℝ) - b * 256| < 1 / 2) :
    nearestIn f8 x = Ext.fin (-(m / 256)) := by
  have ra : roundP 8 a = m / 256 := by
    have e := roundP_eval 8 a (-1) (-8) (by norm_num) (by norm_num; linarith) (by norm_num; linarith) m
      (rne_unique _ _ (Or.inl (by convert ea using 3; norm_num; ring)))
    rw [e]; norm_num; ring
  have rb : roundP 8 b = m / 256 := by
    have e := roundP_eval 8 b (-1) (-8) (by norm_num) (by norm_num; linarith) (by norm_num; linarith) m
      (rne_unique _ _ (Or.inl (by convert eb using 3; norm_num; ring)))
    rw [e]; norm_num; ring
  have r := round_const (by norm_num) ra rb l h
  have neg : x < 0 := by linarith
  rw [nearestIn_mid f8 _ (by rw [abs_of_neg neg]; norm_num; linarith) (by rw [abs_of_neg neg]; norm_num; linarith)
    (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin])]
  rw [show x = -(-x) by ring, roundP_neg, r]

theorem sin8 {s : ℝ} (l : sL ≤ s) (h : s ≤ sH) : nearestIn f8 s = Ext.fin (-1) := by
  have := neg8 (x := s) (a := -sH) (b := -sL) 256 (by norm_num [sH]) (by norm_num [sL]) (by linarith) (by linarith)
    (by rw [abs_lt]; constructor <;> norm_num [sH]) (by rw [abs_lt]; constructor <;> norm_num [sL])
  rw [this]; norm_num

theorem x8 : nearestIn f8 (225 / 512) = Ext.fin (225 / 512) :=
  near_rep f8 (by norm_num) 225 (-9) (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin]) _ (by norm_num)
    (by norm_num)

theorem m1 : nearestIn f8 (-1) = Ext.fin (-1) :=
  near_rep f8 (by norm_num) (-1) 0 (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin]) _ (by norm_num)
    (by norm_num)

theorem prod8 : nearestIn f8 (225 / 512 * (145 / 32768)) = Ext.fin (255 / 131072) := by
  have e := roundP_eval 8 (225 / 512 * (145 / 32768)) (-10) (-17) (by norm_num) (by norm_num) (by norm_num) 255
    (rne_unique _ _ (Or.inl (by rw [abs_lt]; constructor <;> norm_num)))
  rw [nearestIn_mid f8 _ (by norm_num) (by norm_num) (by norm_num) (by norm_num [Bench.RoundedExt.Format.jmin]), e]
  norm_num

theorem sum8 : nearestIn f8 (255 / 131072 + -1) = Ext.fin (-1) := by
  have := neg8 (x := 255 / 131072 + -1) (a := 130817 / 131072) (b := 130817 / 131072) 256 (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by rw [abs_lt]; constructor <;> norm_num)
    (by rw [abs_lt]; constructor <;> norm_num)
  rw [this]; norm_num

/-! ### The two stored values -/

theorem reference_value (seq : Nat) (hseq : 11 % seq = 11) :
    Generic.scalarResult back .reference seq wit 11 0 = Ext.fin (-1) := by
  obtain ⟨c24, e24, l24, u24⟩ := cos24
  obtain ⟨s24, es24, ls24, us24⟩ := sin24
  simp only [Generic.scalarResult, phase_eleven .reference (Or.inl rfl) seq hseq, activeWidth, rotationHalf,
    rotateFirst, rotationPeer, input_x, show (0 : Nat) + 64 = 64 from rfl, input_z, decide_true, if_true,
    show (0 : Nat) < 128 from by decide, show (0 : Nat) < 64 from by decide,
    cos32, sin32, e24, es24, back_store, cos8 l24 u24, sin8 ls24 us24, back_cast16, x8, m1, neg_fin, neg_neg,
    mul8, prod8, one_mul, add8, sum8]

theorem widened_value (seq : Nat) (hseq : 11 % seq = 11) :
    Generic.scalarResult back .widened seq wit 11 0 = Ext.fin (-(255 / 256)) := by
  obtain ⟨c24, e24, l24, u24⟩ := cos24
  obtain ⟨s24, es24, ls24, us24⟩ := sin24
  have w := neg8 (x := 225 / 512 * c24 + 1 * s24) (a := -(225 / 512 * cH + sH)) (b := -(225 / 512 * cL + sL)) 255
    (by norm_num [cH, sH]) (by norm_num [cL, sL]) (by linarith) (by linarith)
    (by rw [abs_lt]; constructor <;> norm_num [cH, sH]) (by rw [abs_lt]; constructor <;> norm_num [cL, sL])
  simp only [Generic.scalarResult, phase_eleven .widened (Or.inr rfl) seq hseq, activeWidth, rotationHalf,
    rotateFirst, rotationPeer, input_x, show (0 : Nat) + 64 = 64 from rfl, input_z, decide_true, if_true,
    Bool.false_eq_true, if_false, show (0 : Nat) < 128 from by decide, show (0 : Nat) < 64 from by decide,
    cos32, sin32, e24, es24, back_widen, neg_fin, neg_neg, back_mul, back_add, back_store, w]
  norm_num

end
end VeriTile.Triton.FP.RotaryPair.Widened

