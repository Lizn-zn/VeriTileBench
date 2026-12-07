import bench.support.FP.Rounded.Model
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
import bench.bug_detection.RoundedKernelPair
import bench.support.FP.DenseTile
import bench.support.FP.SiluExpansion
import Mathlib.Tactic.DSimpPercent
import Mathlib.Util.TermReduce
import bench.support.FP.Lemmas.RMSNorm.Source
import Mathlib.Data.Real.Sqrt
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
import bench.support.FP.Rounded.Single
set_option autoImplicit false
/-! `rmsnorm_w_fp16_roundtrip` (the fp32 weight passes through fp16) is
inequivalent under the rule table. The counterexample keeps fp32 arithmetic
exact and rounds everything else to nearest (ties to even). The weight
4113/4096 = 1 + 2^-8 + 2^-12 is an fp32 value that fp16 cannot hold; rounding it
to fp16 moves the product across a bf16 rounding boundary. -/
namespace VeriTile.Bench.Lemmas.RMSNorm.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open VeriTile.Bench.Lemmas.RMSNorm.SourceGraph
open VeriTile.Bench.Nearest
noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

abbrev N : Rounding := nearestExactSingle

def plans : Plans where
  sums := fun _ _ _ _ _ => FP.Equational.ReductionPlan.withSeed _
  dots := fun k => .fusedChain (List.finRange k) (List.Perm.refl _)
  scans := fun n => FP.Equational.ReductionPlan.withSeed n

def back : Algebra Ext := FP.ScalarReduction.algebra (algebraOf N plans) plans.sums

/-! Arithmetic in the fp32 slot is exact. -/
theorem back_add (a b : ℝ) : back.binary (some .fp32) .real .add (.fin a) (.fin b) = .fin (a + b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, binaryExact, Ext.add]
theorem back_mul (a b : ℝ) : back.binary (some .fp32) .real .mul (.fin a) (.fin b) = .fin (a * b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, binaryExact, Ext.mul]
theorem back_div (a b : ℝ) (h : b ≠ 0) :
    back.binary (some .fp32) .real .div (.fin a) (.fin b) = .fin (a / b) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, binaryExact, Ext.div, h]
theorem back_literal (x : ℝ) : back.literal (some .fp32) .real x = .fin x := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat]
/-- Widening into the fp32 slot is exact. -/
theorem back_widen (s) (a : ℝ) : back.cast (some .fp32) s .real (.fin a) = .fin a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat]
/-- Loading an fp32 word rounds to 24 bits. -/
theorem back_load (a : ℝ) : back.fp32Load (.fin a) = nearestIn ⟨24, 127, -150⟩ a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, format]
/-- Conversion to fp16 rounds to 11 bits with largest exponent 15. -/
theorem back_half (s) (a : ℝ) :
    back.cast (some .fp32) s .fp16 (.fin a) = nearestIn ⟨11, 15, -25⟩ a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, format]
/-- The stored bf16 result rounds to 8 bits. -/
theorem back_store (a : ℝ) : back.cast none .real .bf16 (.fin a) = nearestIn ⟨8, 127, -134⟩ a := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, nearest, kindFormat, format]
/-- The reciprocal square root is rounded to 24 bits after the exact function. -/
theorem back_rsqrt (a : ℝ) : back.unary (some .fp32) .rsqrt (.fin a) =
    if a < 0 then .nan else if a = 0 then .posInf else nearestIn ⟨24, 127, -150⟩ (1 / Real.sqrt a) := by
  simp only [back, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, nearestExactSingle,
    exactSingle, arith, nearest, unaryFin, format, kindFormat]
  split_ifs <;> simp_all

theorem add_fin (d) (a b : ℝ) :
    FP.ScalarArithmetic.add (algebraOf N d) (.fin a) (.fin b) = .fin (a + b) := by
  simp [FP.ScalarArithmetic.add, algebraOf, Rounding.apply, nearestExactSingle, exactSingle, arith, format, binaryExact, Ext.add]

theorem zero_fin (d) : FP.ScalarArithmetic.zero (algebraOf N d) = .fin 0 := by
  simp [FP.ScalarArithmetic.zero, algebraOf, nearestExactSingle, exactSingle, arith]

theorem tree_value {n : Nat} (xs : Fin n → Ext) (f : Fin n → ℝ) (h : ∀ i, xs i = .fin (f i))
    (t : FP.Equational.ReductionTree n) :
    FP.ScalarReduction.value (algebraOf N plans) xs
        (FP.ScalarArithmetic.zero (algebraOf N plans)) t =
      .fin ((t.leaves.map fun o => o.elim 0 f).sum) := by
  induction t with
  | input i => simp [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, h]
  | zero => simp [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, zero_fin]
  | add a b iha ihb =>
      simp only [FP.ScalarReduction.value, FP.Equational.ReductionTree.leaves, iha, ihb, add_fin,
        List.map_append, List.sum_append]

theorem plan_sum_const {n : Nat} (c : ℝ) (p : FP.Equational.ReductionPlan n) :
    (p.tree.leaves.map fun o => o.elim 0 (fun _ : Fin n => c)).sum = n * c := by
  rw [(p.valid.map _).sum_eq]
  simp [List.map_append, List.sum_append, Function.comp_def]

theorem rowSum_const (rows width : Nat) (c : ℝ) (i) :
    back.reduceSum (some .fp32) (shape := [rows,width]) 1 Bool.true (fun _ => Ext.fin c) i =
      .fin (width * c) := by
  show FP.ScalarReduction.value (algebraOf N plans) _ _ _ = _
  refine (tree_value (FP.ScalarReduction.inputs [rows,width] 1 Bool.true (fun _ => Ext.fin c) i)
    (fun _ => c) (fun _ => rfl) _).trans ?_
  rw [plan_sum_const]
  rfl

/-! ### The witness: every input element one, every weight 4113/4096 -/

/-- `1 + 2^-8 + 2^-12`: exactly representable in fp32, not in fp16. -/
def w : ℝ := 4113 / 4096


def start : State Ext where
  mem := fun q _ =>
    if q = "x" then Cell.mk .bf16 (Ext.fin 1)
    else if q = "weight" then Cell.mk .real (Ext.fin w)
    else Cell.mk .bf16 (Ext.fin 0)
  regs := fun _ _ _ => none
  pids := fun _ => 0
  numPids := fun _ => 1
  undef := fun d _ _ => defaultValue d

theorem read_x (n : Nat) : (start.mem "x" n).read .bf16 = Ext.fin 1 := by
  simp [start, Cell.read]

theorem read_w (n : Nat) : (start.mem "weight" n).read .real = Ext.fin w := by
  simp [start, Cell.read]

theorem widened (rows width : Nat) :
    Generic.widenedInput back rows width start = fun _ => Ext.fin 1 := by
  funext i
  simp only [Generic.widenedInput, read_x, back_widen]

/-- The exact reciprocal square root on the all-ones input, and its 24-bit rounding. -/
def t0 : ℝ := 1 / Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001)
def rr : ℝ := roundP 24 t0

theorem t0_pos : 0 < t0 := by
  have pos : (0 : ℝ) < 2048 * (1 * 1) / 2048.0 + 0.000001 := by norm_num
  have := Real.sqrt_pos.mpr pos
  unfold t0; positivity

theorem t0_le : t0 ≤ 1 := by
  have one : (1 : ℝ) ≤ Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001) := by
    rw [Real.one_le_sqrt]; norm_num
  unfold t0
  rw [div_le_one (by linarith)]; exact one

theorem rr_pos : 0 < rr := roundP_pos (by norm_num) t0_pos

theorem rr_le_one : rr ≤ 1 := by
  have := roundP_mono (p := 24) (by norm_num) t0_le
  have one : roundP 24 (1 : ℝ) = 1 := by simpa using roundP_zpow (p := 24) (by norm_num) 0
  rw [one] at this; exact this

theorem t0_ge : 1 - (2 : ℝ) ^ (-(19 : ℤ)) ≤ t0 := by
  have eps : (0 : ℝ) < 2048 * (1 * 1) / 2048.0 + 0.000001 := by norm_num
  have le : Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001) ≤ 2048 * (1 * 1) / 2048.0 + 0.000001 := by
    rw [Real.sqrt_le_left eps.le]; nlinarith
  have sp := Real.sqrt_pos.mpr eps
  unfold t0
  rw [le_div_iff₀ sp]
  have small : (2 : ℝ) ^ (-(19 : ℤ)) = 1 / 524288 := by norm_num
  rw [small]
  have : (1 - 1 / 524288 : ℝ) * (2048 * (1 * 1) / 2048.0 + 0.000001) ≤ 1 := by norm_num
  nlinarith

theorem rr_ge : 1 - (2 : ℝ) ^ (-(19 : ℤ)) ≤ rr := by
  have m := roundP_mono (p := 24) (by norm_num) t0_ge
  have rep : roundP 24 (1 - (2 : ℝ) ^ (-(19 : ℤ))) = 1 - (2 : ℝ) ^ (-(19 : ℤ)) := by
    have h := roundP_of_int_mul (p := 24) (by norm_num) 524287 (-19) (by norm_num)
    have e : ((524287 : ℤ) : ℝ) * (2 : ℝ) ^ (-19 : ℤ) = 1 - (2 : ℝ) ^ (-(19 : ℤ)) := by norm_num
    rw [e] at h; exact h
  rw [rep] at m; exact m

alias nearestIn_small := VeriTile.Bench.RoundedExt.Single.nearestIn_small

theorem rsqrt_value : nearestIn ⟨24, 127, -150⟩ t0 = .fin rr := by
  have lo : (1 : ℝ) / 2 ≤ |t0| := by
    rw [abs_of_pos t0_pos]
    have := t0_ge
    have small : (2 : ℝ) ^ (-(19 : ℤ)) = 1 / 524288 := by norm_num
    rw [small] at this; linarith
  have hi : |t0| ≤ 2 := by rw [abs_of_pos t0_pos]; linarith [t0_le]
  exact nearestIn_small _ _ lo hi (by norm_num) (by norm_num [Format.jmin])

/-- The weight survives the fp32 load unchanged. -/
theorem load_w : nearestIn ⟨24, 127, -150⟩ w = .fin w := by
  rw [nearestIn_small _ _ (by rw [abs_of_pos] <;> norm_num [w]) (by rw [abs_of_pos] <;> norm_num [w])
    (by norm_num) (by norm_num [Format.jmin])]
  have h := roundP_of_int_mul (p := 24) (by norm_num) 4113 (-12) (by norm_num)
  have e : ((4113 : ℤ) : ℝ) * (2 : ℝ) ^ (-12 : ℤ) = w := by norm_num [w]
  rw [e] at h; rw [h]

/-- Rounded to fp16 it becomes `257/256 = 1 + 2^-8`. -/
theorem half_w : nearestIn ⟨11, 15, -25⟩ w = .fin (257 / 256) := by
  rw [nearestIn_small _ _ (by rw [abs_of_pos] <;> norm_num [w]) (by rw [abs_of_pos] <;> norm_num [w])
    (by norm_num) (by norm_num [Format.jmin])]
  have h := roundP_unit (p := 11) (by norm_num) (x := w) (by norm_num [w]) (by norm_num [w]) 1028
    (rne_unique _ _ (Or.inl (by norm_num [w, abs_lt])))
  rw [h]; norm_num

theorem z_bounds : 1 - (2 : ℝ) ^ (-(19 : ℤ)) ≤ 1 * rr ∧ 1 * rr ≤ 1 := by
  rw [one_mul]; exact ⟨rr_ge, rr_le_one⟩

/-- Original: the stored bf16 value. -/
theorem original_value (i : TileIndex [16,2048]) :
    Generic.result back Bool.false 16 2048 2048.0 start i = Ext.fin (roundP 8 (w * (1 * rr))) := by
  have nz : (2048.0 : ℝ) ≠ 0 := by norm_num
  have h1 : ¬ ((2048 : ℝ) * (1 * 1) / 2048.0 + 0.000001 < 0) := by norm_num
  have h2 : ¬ ((2048 : ℝ) * (1 * 1) / 2048.0 + 0.000001 = 0) := by norm_num
  have small : |w * (1 * rr)| ≤ 2 := by
    have zb := z_bounds
    have zpos : (0 : ℝ) < 1 * rr := by linarith [rr_pos]
    rw [abs_of_pos (mul_pos (by norm_num [w]) zpos)]
    have : w ≤ 2 := by norm_num [w]
    nlinarith [zb.2]
  have big : (1 : ℝ) / 2 ≤ |w * (1 * rr)| := by
    have zb := z_bounds
    have zpos : (0 : ℝ) < 1 * rr := by linarith [rr_pos]
    rw [abs_of_pos (mul_pos (by norm_num [w]) zpos)]
    have s : (2 : ℝ) ^ (-(19 : ℤ)) = 1 / 524288 := by norm_num
    have h1 := zb.1; rw [s] at h1
    have : (1 : ℝ) ≤ w := by norm_num [w]
    nlinarith
  simp only [Generic.result, Generic.scale, Generic.normalized, Generic.sumSquares, widened,
    back_mul, rowSum_const, back_literal, back_div _ _ nz, back_add, back_rsqrt, read_w,
    back_load, load_w, back_store, Bool.false_eq_true, if_false, Nat.cast_ofNat, h1, h2]
  rw [show (1 : ℝ) / Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001) = t0 from rfl, rsqrt_value]
  simp only [back_mul, back_store]
  exact nearestIn_small _ _ big small (by norm_num) (by norm_num [Format.jmin])

/-- Candidate: the weight is first rounded to fp16. -/
theorem candidate_value (i : TileIndex [16,2048]) :
    Generic.result back Bool.true 16 2048 2048.0 start i =
      Ext.fin (roundP 8 (257 / 256 * (1 * rr))) := by
  have nz : (2048.0 : ℝ) ≠ 0 := by norm_num
  have h1 : ¬ ((2048 : ℝ) * (1 * 1) / 2048.0 + 0.000001 < 0) := by norm_num
  have h2 : ¬ ((2048 : ℝ) * (1 * 1) / 2048.0 + 0.000001 = 0) := by norm_num
  have small : |(257 / 256 : ℝ) * (1 * rr)| ≤ 2 := by
    have zb := z_bounds
    have zpos : (0 : ℝ) < 1 * rr := by linarith [rr_pos]
    rw [abs_of_pos (mul_pos (by norm_num) zpos)]
    nlinarith [zb.2]
  have big : (1 : ℝ) / 2 ≤ |(257 / 256 : ℝ) * (1 * rr)| := by
    have zb := z_bounds
    have zpos : (0 : ℝ) < 1 * rr := by linarith [rr_pos]
    rw [abs_of_pos (mul_pos (by norm_num) zpos)]
    have s : (2 : ℝ) ^ (-(19 : ℤ)) = 1 / 524288 := by norm_num
    have h1 := zb.1; rw [s] at h1
    nlinarith
  simp only [Generic.result, Generic.scale, Generic.normalized, Generic.sumSquares, widened,
    back_mul, rowSum_const, back_literal, back_div _ _ nz, back_add, back_rsqrt, read_w,
    back_load, load_w, back_half, half_w, back_widen, if_true, if_false, Nat.cast_ofNat, h1, h2]
  rw [show (1 : ℝ) / Real.sqrt (2048 * (1 * 1) / 2048.0 + 0.000001) = t0 from rfl, rsqrt_value]
  simp only [back_mul, back_store]
  exact nearestIn_small _ _ big small (by norm_num) (by norm_num [Format.jmin])

/-! ### Assembly -/

def left : State Ext := (Generic.execution back Bool.false 16 2048 2048.0 start).val
def right : State Ext := (Generic.execution back Bool.true 16 2048 2048.0 start).val

theorem left_cell : left.mem "out" 0 = Cell.mk .bf16 (Ext.fin (roundP 8 (w * (1 * rr)))) := by
  have h := Generic.output_cell back Bool.false 16 2048 2048.0 start
    (⟨0, by decide⟩,⟨0, by decide⟩,PUnit.unit)
  simp only [offset, Nat.zero_mul, Nat.zero_add, original_value] at h
  unfold left
  exact h

theorem right_cell :
    right.mem "out" 0 = Cell.mk .bf16 (Ext.fin (roundP 8 (257 / 256 * (1 * rr)))) := by
  have h := Generic.output_cell back Bool.true 16 2048 2048.0 start
    (⟨0, by decide⟩,⟨0, by decide⟩,PUnit.unit)
  simp only [offset, Nat.zero_mul, Nat.zero_add, candidate_value] at h
  unfold right
  exact h

end
end VeriTile.Bench.Lemmas.RMSNorm.Rounded

