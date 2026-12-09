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
import VeriTile.Triton.DSL.PythonConstants
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.RMSNorm.Source
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.Complex.ExponentialBounds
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
import bench.support.FP.Lemmas.RMSDivision.Rounded
import bench.support.FP.Lemmas.RMSDivision.Source
import bench.support.FP.Lemmas.LogDomainSoftmax.ExtExecution
import bench.support.FP.Lemmas.LogDomainSoftmax.RoundedCerts
import bench.support.FP.Lemmas.LogDomainSoftmax.Source
import bench.support.FP.Lemmas.RMSNorm.Execution
import bench.support.FP.Lemmas.RMSNorm.Model
set_option autoImplicit false
/-! `ben_softmax_logdomain` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Each row of `x` holds `0` in lane 0, `v = -73/256` in lanes 1–109 and
`-200` in the remaining lanes.

The row maximum is `0`. Lanes 1–109 exponentiate to `E = 12614734 · 2^-24`
(the fp32 rounding of `2^(v·c)`, with `c` the fp32 constant `log2 e`), lanes
beyond 109 to `0`, so the row sum is `s = 1 + 109·E`.

* The original stores `E / s` in lane 1. This lies just below the bf16
  midpoint `148.5 · 2^-14` and rounds to `148 · 2^-14 = 37/4096`.
* The candidate stores `exp(v - log s)`. `log s` rounds to
  `L = 9265887 · 2^-21`, and `2^((v - L)·c)` rounds to
  `Y = 9732097 · 2^-30`. This lies just above the same midpoint and rounds to
  `149 · 2^-14`. -/
namespace VeriTile.Bench.Lemmas.LogDomainSoftmax.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
open VeriTile.Bench.Lemmas.LogDomainSoftmax.RoundedExec
open VeriTile.Bench.Lemmas.LogDomainSoftmax.RoundedCerts (E_bounds L_bounds Y_bounds)
open VeriTile.Bench.Lemmas.RMSDivision.Rounded (round_at)
open VeriTile.Bench.Lemmas.BF16AttentionSoftmax.Rounded (tiny_zero back_exp_fin)
open VeriTile.Triton.FP.LogSoftmax (source)
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000

/-! ### Scalar facts -/

theorem back_log (a : ℝ) : back.unary (some .fp32) .log (.fin a) =
    if a < 0 then .nan else if a = 0 then .negInf else nearestIn f24 (Real.log a) := by
  simp only [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle,
    exactSingle, arith, nearest, unaryFin, format, kindFormat]
  split_ifs <;> simp_all

abbrev v : ℝ := -73 / 256
abbrev Ev : ℝ := 12614734 * 2 ^ (-24 : ℤ)
abbrev Sv : ℝ := 1 + 109 * Ev
abbrev Lv : ℝ := 9265887 * 2 ^ (-21 : ℤ)
abbrev Yv : ℝ := 9732097 * 2 ^ (-30 : ℤ)

theorem E_value : nearestIn f24 ((2 : ℝ) ^ ((v + -0) * 1.4426950408889634)) = .fin Ev := by
  have e : ((v + -0) * 1.4426950408889634 : ℝ) = ((-526583689924471641/1280000000000000000 : ℝ)) := by norm_num
  rw [e]
  have b := E_bounds
  rw [round_at f24 (by norm_num) (by norm_num [Format.jmin]) (-1) (by norm_num) (by norm_num) 12614734 _
    (le_trans (by norm_num) b.1.le) (lt_trans b.2 (by norm_num))
    (lt_of_le_of_lt (by norm_num) b.1) (lt_of_lt_of_le b.2 (by norm_num))]
  norm_num

theorem L_value : nearestIn f24 (Real.log Sv) = .fin Lv := by
  have e : Sv = (695891611/8388608 : ℝ) := by norm_num
  rw [e]
  have b := L_bounds
  rw [round_at f24 (by norm_num) (by norm_num [Format.jmin]) 2 (by norm_num) (by norm_num) 9265887 _
    (le_trans (by norm_num) b.1.le) (lt_trans b.2 (by norm_num))
    (lt_of_le_of_lt (by norm_num) b.1) (lt_of_lt_of_le b.2 (by norm_num))]
  norm_num

theorem Y_value : nearestIn f24 ((2 : ℝ) ^ ((v + -0 + -Lv) * 1.4426950408889634)) = .fin Yv := by
  have e : ((v + -0 + -Lv) * 1.4426950408889634 : ℝ) =
      ((-71153019709548843740751/10485760000000000000000 : ℝ)) := by norm_num
  rw [e]
  have b := Y_bounds
  rw [round_at f24 (by norm_num) (by norm_num [Format.jmin]) (-7) (by norm_num) (by norm_num) 9732097 _
    (le_trans (by norm_num) b.1.le) (lt_trans b.2 (by norm_num))
    (lt_of_le_of_lt (by norm_num) b.1) (lt_of_lt_of_le b.2 (by norm_num))]
  norm_num

theorem tiny_value : nearestIn f24 ((2 : ℝ) ^ ((-200 + -0 : ℝ) * 1.4426950408889634)) = .fin 0 := by
  apply tiny_zero (Real.rpow_pos_of_pos (by norm_num) _)
  rw [← Real.rpow_intCast]
  exact Real.rpow_le_rpow_of_exponent_le (by norm_num) (by norm_num)

theorem original_round : nearestIn f8 (Ev / Sv) = .fin (37 / 4096) := by
  rw [round_at f8 (by norm_num) (by norm_num [Format.jmin]) (-7) (by norm_num) (by norm_num) 148 _
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
  norm_num

theorem candidate_round : nearestIn f8 Yv = .fin (149 / 16384) := by
  rw [round_at f8 (by norm_num) (by norm_num [Format.jmin]) (-7) (by norm_num) (by norm_num) 149 _
    (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
  norm_num

/-! ### The witness -/

def xWord (j : Nat) : ℝ := if j = 0 then 0 else if j ≤ 109 then v else -200

def start : State Ext where
  mem := fun q a =>
    if q = "x" then Cell.mk .bf16 (Ext.fin (xWord (a % 256)))
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

/-! ### Row 0 -/

abbrev row0 : Fin 16 := ⟨0, by decide⟩

theorem widened (j : Fin 256) : widen back 16 256 start (row0, j, PUnit.unit) = Ext.fin (xWord j.val) := by
  show back.cast (some .fp32) .bf16 .real (Cell.read .bf16 (start.mem "x" (0 * 256 + j.val))) = _
  have m : (0 * 256 + j.val) % 256 = j.val := by have := j.isLt; omega
  show back.cast (some .fp32) .bf16 .real (Cell.read .bf16 (Cell.mk .bf16 (Ext.fin (xWord ((0 * 256 + j.val) % 256))))) = _
  simp only [Cell.read, dite_true, m]
  exact back_widen _ _

theorem row_max : maxima back 16 256 start (row0, (0 : Fin 1), PUnit.unit) = Ext.fin 0 := by
  show pickFold Ext.maxNum .negInf ((List.finRange 256).map
    (axisLanes [16,256] 1 Bool.true (widen back 16 256 start) (row0, (0 : Fin 1), PUnit.unit))) = _
  rw [show (256 : Nat) = 255 + 1 from rfl, List.finRange_succ]
  show List.foldl Ext.maxNum (widen back 16 256 start (row0, (0 : Fin 256), PUnit.unit)) _ = _
  rw [widened, show xWord (0 : Fin 256).val = 0 from by simp [xWord]]
  apply Exact.foldl_max_le
  intro x hx
  obtain ⟨k, -, rfl⟩ := List.mem_map.mp hx
  right
  refine ⟨xWord k.val, ?_, widened k⟩
  unfold xWord; split_ifs <;> norm_num

theorem centered (j : Fin 256) : center back 16 256 start (row0, j, PUnit.unit) = Ext.fin (xWord j.val + -0) := by
  show back.binary (some .fp32) .real .sub (widen back 16 256 start (row0, j, PUnit.unit))
    (maxima back 16 256 start (row0, (0 : Fin 1), PUnit.unit)) = _
  rw [widened, row_max, back_sub]

def eWord (j : Nat) : ℝ := if j = 0 then 1 else if j ≤ 109 then Ev else 0

theorem exponent_lane (j : Fin 256) : exponent back 16 256 start (row0, j, PUnit.unit) = Ext.fin (eWord j.val) := by
  show back.unary (some .fp32) .exp (center back 16 256 start (row0, j, PUnit.unit)) = _
  rw [centered, back_exp_fin]
  unfold xWord eWord
  split_ifs
  · norm_num; exact one24
  · exact E_value
  · exact tiny_value

theorem total : totals back 16 256 start (row0, (0 : Fin 1), PUnit.unit) = Ext.fin Sv := by
  show back.reduceSum (some .fp32) (shape := [16,256]) 1 Bool.true (exponent back 16 256 start) _ = _
  rw [sum_row _ _ (fun k : Fin 256 => eWord k.val) (fun k => exponent_lane k)]
  congr 1
  have split : ∀ k : Fin 256, eWord k.val =
      (if k.val = 0 then 1 else 0) + (if 1 ≤ k.val ∧ k.val ≤ 109 then Ev else 0) := by
    intro k; unfold eWord; split_ifs <;> first | omega | simp
  simp only [split, Finset.sum_add_distrib]
  rw [Finset.sum_eq_single_of_mem (f := fun k : Fin 256 => if (k : Nat) = 0 then (1 : ℝ) else 0)
    (0 : Fin 256) (Finset.mem_univ _) (fun b _ hb => if_neg (fun h => hb (Fin.ext h)))]
  rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, Finset.sum_const, nsmul_eq_mul]
  have card : (Finset.univ.filter (fun k : Fin 256 => 1 ≤ k.val ∧ k.val ≤ 109)).card = 109 := by decide
  rw [card]
  norm_num

abbrev lane1 : Fin 256 := ⟨1, by decide⟩

/-! ### Assembly -/

end
end VeriTile.Bench.Lemmas.LogDomainSoftmax.Rounded

