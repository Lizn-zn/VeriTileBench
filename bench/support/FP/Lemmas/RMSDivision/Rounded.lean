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
import bench.support.FP.Rounded.SingleRows
import VeriTile.Triton.DSL.PythonConstants
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.RMSNorm.Source
import Mathlib.Tactic.DSimpPercent
import Mathlib.Util.TermReduce
import Mathlib.Data.Real.Sqrt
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
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
import bench.support.FP.Lemmas.AttentionNoMaxSub.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.RMSDivision.ExtExecution
import bench.support.FP.Lemmas.RMSDivision.Source
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.RMSNorm.Model
set_option autoImplicit false
/-! `ben_rms_div_vs_rsqrt` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Row 0 of `x` is `104` in lane 0 and zero elsewhere; every weight is
`w = 11909625 · 2^-29`. The variance is `V = 104²/2048 + 10^-6`.

The original multiplies by `rsqrt V`, which rounds to `A = 14600963 · 2^-25`;
the candidate divides by `sqrt V`, which rounds to `B = 9638919 · 2^-22`.
Then `w · 104 · A` lies just above the bf16 midpoint `257/256` and rounds to
`129/128`, while `w · 104 / B` lies just below it and rounds to `1`. -/
namespace VeriTile.Bench.Lemmas.RMSDivision.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.RMSDivision.RoundedExec
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic (widenedInput)
open VeriTile.Bench.Lemmas.RMSDivision.SourceGraph (source)
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (roundP_at)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000

/-! ### Scalar rounding facts -/

theorem back_sqrt (a : ℝ) : back.unary (some .fp32) .sqrt (.fin a) =
    if a < 0 then .nan else nearestIn f24 (Real.sqrt a) := by
  simp only [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle,
    exactSingle, arith, nearest, unaryFin, format, kindFormat]
  split_ifs <;> simp_all

/-- Rounding a positive value in a known binade to a known grid point. -/
theorem round_at (f : Format) (he : 127 ≤ f.emax) (hj : f.jmin + f.prec ≤ -99)
    (e : ℤ) (hel : -90 ≤ e) (heu : e ≤ 90) (m : ℤ) (x : ℝ)
    (h1 : (2 : ℝ) ^ e ≤ x) (h2 : x < (2 : ℝ) ^ (e + 1))
    (lo : ((m : ℝ) - 1 / 2) * (2 : ℝ) ^ (e - ((f.prec : ℤ) - 1)) < x)
    (hi : x < ((m : ℝ) + 1 / 2) * (2 : ℝ) ^ (e - ((f.prec : ℤ) - 1))) :
    nearestIn f x = .fin ((m : ℝ) * (2 : ℝ) ^ (e - ((f.prec : ℤ) - 1))) := by
  have pe : 0 < (2 : ℝ) ^ e := zpow_pos (by norm_num) e
  have xpos : 0 < x := lt_of_lt_of_le pe h1
  have ps : 0 < (2 : ℝ) ^ (e - ((f.prec : ℤ) - 1)) := zpow_pos (by norm_num) _
  have u : x / (2 : ℝ) ^ (e - ((f.prec : ℤ) - 1)) < (m : ℝ) + 1 / 2 := by rw [div_lt_iff₀ ps]; exact hi
  have v : (m : ℝ) - 1 / 2 < x / (2 : ℝ) ^ (e - ((f.prec : ℤ) - 1)) := by rw [lt_div_iff₀ ps]; exact lo
  rw [nearestIn_mid f x ?_ ?_ he hj, roundP_at e h1 h2 m (rne_unique _ _ (Or.inl ?_))]
  · rw [abs_lt]
    constructor <;> linarith
  · rw [abs_of_pos xpos]
    exact le_trans (zpow_le_zpow_right₀ (by norm_num) (by omega)) h1
  · rw [abs_of_pos xpos]
    exact le_trans h2.le (zpow_le_zpow_right₀ (by norm_num) (by omega))

/-! ### The witness numbers -/

abbrev V : ℝ := 104 * 104 / 2048.0 + 0.000001
abbrev W : ℝ := 11909625 * 2 ^ (-29 : ℤ)
abbrev A : ℝ := 14600963 * 2 ^ (-25 : ℤ)
abbrev B : ℝ := 9638919 * 2 ^ (-22 : ℤ)

theorem V_pos : 0 < V := by norm_num

theorem rsqrt_value : nearestIn f24 (1 / Real.sqrt V) = .fin A := by
  have sq : 0 < Real.sqrt V := Real.sqrt_pos.mpr V_pos
  have lo : ((14600963 : ℤ) - 1 / 2 : ℝ) * 2 ^ ((-2 : ℤ) - ((24 : ℕ) - 1 : ℤ)) < 1 / Real.sqrt V := by
    rw [lt_one_div (by norm_num) sq, Real.sqrt_lt' (by norm_num)]
    norm_num
  have hi : 1 / Real.sqrt V < ((14600963 : ℤ) + 1 / 2 : ℝ) * 2 ^ ((-2 : ℤ) - ((24 : ℕ) - 1 : ℤ)) := by
    rw [one_div_lt sq (by norm_num), Real.lt_sqrt (by norm_num)]
    norm_num
  have bot : (2 : ℝ) ^ (-2 : ℤ) ≤ 1 / Real.sqrt V := by
    refine le_trans ?_ lo.le; norm_num
  have top : 1 / Real.sqrt V < (2 : ℝ) ^ ((-2 : ℤ) + 1) := by
    refine lt_trans hi ?_; norm_num
  rw [round_at f24 (by norm_num) (by norm_num [Format.jmin]) (-2) (by norm_num) (by norm_num) 14600963 _
    bot top lo hi]
  norm_num

theorem sqrt_value : nearestIn f24 (Real.sqrt V) = .fin B := by
  have lo : ((9638919 : ℤ) - 1 / 2 : ℝ) * 2 ^ ((1 : ℤ) - ((24 : ℕ) - 1 : ℤ)) < Real.sqrt V := by
    rw [Real.lt_sqrt (by norm_num)]
    norm_num
  have hi : Real.sqrt V < ((9638919 : ℤ) + 1 / 2 : ℝ) * 2 ^ ((1 : ℤ) - ((24 : ℕ) - 1 : ℤ)) := by
    rw [Real.sqrt_lt' (by norm_num)]
    norm_num
  have bot : (2 : ℝ) ^ (1 : ℤ) ≤ Real.sqrt V := by
    refine le_trans ?_ lo.le; norm_num
  have top : Real.sqrt V < (2 : ℝ) ^ ((1 : ℤ) + 1) := by
    refine lt_trans hi ?_; norm_num
  rw [round_at f24 (by norm_num) (by norm_num [Format.jmin]) 1 (by norm_num) (by norm_num) 9638919 _
    bot top lo hi]
  norm_num

theorem original_round : nearestIn f8 (W * (104 * A)) = .fin (129 / 128) := by
  rw [round_at f8 (by norm_num) (by norm_num [Format.jmin]) 0 (by norm_num) (by norm_num) 129 _
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
  norm_num

theorem candidate_round : nearestIn f8 (W * (104 / B)) = .fin 1 := by
  rw [round_at f8 (by norm_num) (by norm_num [Format.jmin]) 0 (by norm_num) (by norm_num) 128 _
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
  norm_num

/-! ### The witness -/

def xWord (a : Nat) : ℝ := if a = 0 then 104 else 0

def start : State Ext where
  mem := fun q a =>
    if q = "x" then Cell.mk .bf16 (Ext.fin (xWord a))
    else if q = "weight" then Cell.mk .real (Ext.fin W)
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

/-! ### Output cell 0 -/

theorem widened (i : TileIndex [16,2048]) :
    widenedInput back 16 2048 start i = Ext.fin (if i.1.val = 0 ∧ i.2.1.val = 0 then 104 else 0) := by
  have e : (VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.offset i = 0) ↔
      (i.1.val = 0 ∧ i.2.1.val = 0) := by
    simp only [VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.offset]
    constructor
    · intro h
      rcases Nat.eq_zero_of_add_eq_zero h with ⟨h1, h2⟩
      exact ⟨by rcases Nat.mul_eq_zero.mp h1 with h | h <;> omega, h2⟩
    · rintro ⟨h1, h2⟩; rw [h1, h2]
  show back.cast (some .fp32) .bf16 .real (Cell.read .bf16
    (start.mem "x" (VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.offset i))) = _
  simp [start, Cell.read, xWord, e, back_widen]

theorem squares : VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.sumSquares back 16 2048 start
    ((⟨0, by decide⟩ : Fin 16), (0 : Fin 1), PUnit.unit) = Ext.fin (104 * 104) := by
  unfold VeriTile.Bench.Lemmas.RMSNorm.SourceGraph.Generic.sumSquares
  rw [sum_row _ _ (fun l : Fin 2048 => if l.val = 0 then 104 * 104 else 0)]
  · congr 1
    rw [Finset.sum_eq_single_of_mem (f := fun k : Fin 2048 => if (k : Nat) = 0 then (104 * 104 : ℝ) else 0)
      (0 : Fin 2048) (Finset.mem_univ _) (fun b _ hb => if_neg (fun h => hb (Fin.ext h)))]
    simp
  · intro l
    show back.binary (some .fp32) .real .mul (widenedInput back 16 2048 start ((⟨0, by decide⟩ : Fin 16),l,PUnit.unit))
      (widenedInput back 16 2048 start ((⟨0, by decide⟩ : Fin 16),l,PUnit.unit)) = _
    rw [widened]
    by_cases h : l.val = 0
    · simp only [h, and_self, ↓reduceIte, back_mul]
    · simp only [h, and_false, ↓reduceIte, back_mul, mul_zero]

theorem weight_value : back.fp32Load (Cell.read .real (start.mem "weight" 0)) = Ext.fin W := by
  show back.fp32Load (Cell.read .real (Cell.mk .real (Ext.fin W))) = _
  simp only [Cell.read, dite_true]
  rw [back_load]
  exact near24 11909625 (-29) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)

/-! ### Assembly -/

end
end VeriTile.Bench.Lemmas.RMSDivision.Rounded

