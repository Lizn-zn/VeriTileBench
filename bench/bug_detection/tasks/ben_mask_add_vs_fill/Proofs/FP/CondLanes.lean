import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.CondFullSafety
import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.CondBound

/-! `ben_mask_add_vs_fill` is equivalent under the rule table. Its row
`MMA-ADD-ZERO` (`MmaAddZero`: a tensor-core step adding zero products leaves
its accumulator unchanged) makes padding zeros in a matrix product exact.

The kernels differ in one statement: the original adds
`tl.where(blocked, -inf, 0.0)` to the scores, the candidate fills
`tl.where(blocked, -inf, s)`. Under `MmaAddZero` every entry of `q·k` is finite
(`CondBound.entry_bound`), so every scaled score `s` is a finite
representable value. On a blocked lane `s + (-inf) = -inf`, the candidate's
fill. On an open lane `s + 0` rounds to `s` (`exactOn`). The scores agree
lane by lane, so the probabilities, the outputs and the whole loop over heads
agree. -/
namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.CondEquivalent
open VeriTile.Bench.Lemmas.MaskFill
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt
open VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph.OnCond
open VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.CondBound (entry_bound)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 8000000
set_option linter.unusedSimpArgs false

abbrev A (r : Rounding) (plans : Plans) : Algebra Ext :=
  FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def spec : DotSpec := ⟨id, some .mma, some .mma, .fp32⟩

/-- The backend's bf16 tensor-core product at precision tag `p`. -/
def product (r : Rounding) (plans : Plans) (p : Option ComputeDType) :
    {m k n : Nat} → Values Ext .bf16 [m,k] → Values Ext .bf16 [k,n] → Values Ext .real [m,n] :=
  fun {_ _ _} a b i => ofFloat .fp32 (RoundedExt.dotValues r p spec plans.dots []
    (fun j => toFloat .bf16 (a j)) (fun j => toFloat .bf16 (b j)) none i)

def oracle (r : Rounding) (plans : Plans) : DotOracle :=
  ⟨product r plans none, product r plans (some .fp32)⟩

theorem supported (r : Rounding) (plans : Plans) : DotSupport (A r plans) (oracle r plans) := by
  constructor
  · intro m k n a b
    show (algebraOf r plans).dotTyped none .bf16 .bf16 .fp32 {} (batch := []) a b = _
    simp only [algebraOf, dotSpec, format]
    simp
    rfl
  · intro m k n a b
    show (algebraOf r plans).dotTyped (some .fp32) .bf16 .bf16 .fp32 {} (batch := []) a b = _
    simp only [algebraOf, dotSpec, format]
    simp
    rfl

/-! ### Single roundings -/

theorem crude (r : Rounding) (k : Kind) (p : Option ComputeDType) (d : FloatDType)
    (hk : slack k ≤ 2) (hu : roundoff p d ≤ 1 / 4) (ht : tiny p d ≤ 1 / 4)
    (hS : (2 : ℝ) ^ 100 ≤ safeMax p d) (x : ℝ) (hx : |x| ≤ 2 ^ 100) :
    ∃ y, r.round k p d x = .fin y ∧ y ∈ r.grid p d ∧ |y| ≤ 2 * |x| + 1 := by
  obtain ⟨y, hy⟩ := r.finite k p d x (hx.trans hS)
  have near := r.near k p d x y hy
  refine ⟨y, hy, r.into _ _ _ _ _ hy, ?_⟩
  have u0 : 0 ≤ roundoff p d := (zpow_pos (by norm_num) _).le
  have t0 : 0 ≤ tiny p d := (zpow_pos (by norm_num) _).le
  have inner : roundoff p d * |x| + tiny p d ≤ |x| / 4 + 1 / 4 := by
    have := mul_le_mul_of_nonneg_right hu (abs_nonneg x); linarith
  have near2 : |y - x| ≤ 2 * (|x| / 4 + 1 / 4) :=
    near.trans (mul_le_mul hk inner (by positivity) (by norm_num))
  have tri : |y| ≤ |y - x| + |x| := by
    calc |y| = |(y - x) + x| := by ring_nf
      _ ≤ _ := abs_add_le _ _
  linarith [abs_nonneg x]

theorem real_step (r : Rounding) (x : ℝ) (hx : |x| ≤ 2 ^ 100) :
    ∃ y, r.round none (some .fp32) .real x = .fin y ∧ y ∈ r.grid (some .fp32) .real ∧ |y| ≤ 2 * |x| + 1 :=
  crude r none (some .fp32) .real (by norm_num [slack]) (by simp [roundoff, format]; norm_num)
    (by simp [tiny, format]; norm_num) (by simp [safeMax, format]; norm_num) x hx

theorem bf16_step (r : Rounding) (x : ℝ) (hx : |x| ≤ 2 ^ 100) :
    ∃ y, r.round none none .bf16 x = .fin y ∧ y ∈ r.grid none .bf16 ∧ |y| ≤ 2 * |x| + 1 :=
  crude r none none .bf16 (by norm_num [slack]) (by simp [roundoff, format]; norm_num)
    (by simp [tiny, format]; norm_num) (by simp [safeMax, format]; norm_num) x hx

theorem lib_step (r : Rounding) (x : ℝ) (hx : |x| ≤ 2 ^ 100) :
    ∃ y, r.round none (some .fp32) .real x = .fin y ∧ |y| ≤ 2 * |x| + 1 := by
  obtain ⟨y, hy, -, b⟩ := real_step r x hx
  exact ⟨y, hy, b⟩

/-! ### The scale constant -/

theorem literal_near (r : Rounding) (x : ℝ) (hx : |x| ≤ 2 ^ 100) :
    ∃ y, r.round none (some .fp32) .real x = .fin y ∧ |y - x| ≤ |x| / 2 ^ 24 + 1 / 2 ^ 150 := by
  have hS : |x| ≤ safeMax (some .fp32) .real := by
    simp [safeMax, format]; linarith [show (2 : ℝ) ^ 100 ≤ 2 ^ 127 by norm_num]
  obtain ⟨y, hy⟩ := r.finite none (some .fp32) .real x hS
  have near := r.near none (some .fp32) .real x y hy
  simp only [slack, roundoff, tiny, format] at near
  refine ⟨y, hy, ?_⟩
  norm_num at near ⊢
  linarith

theorem scale_fin (r : Rounding) (plans : Plans) :
    ∃ c, scale (A r plans) (oracle r plans) (supported r plans) = .fin c ∧ |c| ≤ 2 ^ 3 := by
  obtain ⟨a, ha, ea⟩ := literal_near r 128 (by norm_num)
  obtain ⟨b, hb, eb⟩ := literal_near r (-1/2) (by norm_num)
  have a1 : 1 ≤ a := by
    have := (abs_le.mp ea).1; norm_num at this; linarith
  have b0 : b ≤ 0 := by
    have := (abs_le.mp eb).2; norm_num at this; linarith
  have apos : 0 < a := by linarith
  have pw0 : 0 ≤ a ^ b := Real.rpow_nonneg apos.le b
  have pw1 : a ^ b ≤ 1 := Real.rpow_le_one_of_one_le_of_nonpos a1 b0
  have pab : |a ^ b| ≤ 1 := by rw [abs_of_nonneg pw0]; exact pw1
  obtain ⟨c1, hc1, bc1⟩ := lib_step r (a ^ b) (by linarith)
  have c13 : |c1| ≤ 3 := by linarith
  obtain ⟨c, hc, bc⟩ := lib_step r c1 (by linarith)
  refine ⟨c, ?_, ?_⟩
  · simp [scale, A, FP.ScalarReduction.algebra, algebraOf, ha, hb, binaryExact, Ext.pow, apos,
      Rounding.apply, hc1, hc]
  · linarith

/-! ### Scores agree lane by lane -/

/-- The q and k inputs read back finite values within the standard bound. -/
def Good (mem : RegionName → Nat → Cell Ext) : Prop :=
  ∀ n < 32768, (∃ a, Cell.read .bf16 (mem "q" n) = .fin a ∧ |a| ≤ 2 ^ 15) ∧
    (∃ a, Cell.read .bf16 (mem "k" n) = .fin a ∧ |a| ≤ 2 ^ 15)

theorem score_entry (r : Rounding) (plans : Plans) (hm : MmaAddZero r)
    (mem : RegionName → Nat → Cell Ext) (good : Good mem) (head : Nat) (hh : head < 16)
    (i : TileIndex [16,16]) :
    ∃ v, (oracle r plans).score (qValues mem 16 128 head) (kValues mem 16 128 head) i = .fin v ∧
      |v| ≤ 2 ^ 39 := by
  obtain ⟨ii, jj, ⟨⟩⟩ := i
  have hq : ∀ t : Fin 128, ∃ a, qValues mem 16 128 head (ii,t,PUnit.unit) = .fin a ∧ |a| ≤ 2 ^ 15 := by
    intro t
    exact (good ((head*16+ii.val)*128+t.val) (by have := ii.isLt; have := t.isLt; nlinarith)).1
  have hk : ∀ t : Fin 128, ∃ a, kValues mem 16 128 head (t,jj,PUnit.unit) = .fin a ∧ |a| ≤ 2 ^ 15 := by
    intro t
    exact (good ((head*16+jj.val)*128+t.val) (by have := jj.isLt; have := t.isLt; nlinarith)).2
  choose a ha ba using hq
  choose b hb bb using hk
  exact entry_bound r hm none (by norm_num) (plans.dots 128) _ _ a b ha hb ba bb

theorem lane_eq (r : Rounding) (plans : Plans) (hm : MmaAddZero r)
    (mem : RegionName → Nat → Cell Ext) (good : Good mem) (head : Nat) (hh : head < 16) :
    scores (A r plans) (oracle r plans) (supported r plans) Bool.true mem 16 128 head =
      scores (A r plans) (oracle r plans) (supported r plans) Bool.false mem 16 128 head := by
  funext i
  obtain ⟨v, hv, bv⟩ := score_entry r plans hm mem good head hh i
  obtain ⟨c, hc, bc⟩ := scale_fin r plans
  obtain ⟨w, hw, -, bw⟩ := bf16_step r v (by linarith [show (2 : ℝ) ^ 39 ≤ 2 ^ 100 by norm_num])
  obtain ⟨w2, hw2, -, bw2⟩ := real_step r w (by linarith [show (2 : ℝ) ^ 39 ≤ 2 ^ 90 by norm_num])
  have bprod : |w2 * c| ≤ 2 ^ 100 := by
    rw [abs_mul]
    have h1 : |w2| * |c| ≤ |w2| * 2 ^ 3 := mul_le_mul_of_nonneg_left bc (abs_nonneg _)
    have h2 : |w2| ≤ 2 ^ 42 := by linarith
    nlinarith [abs_nonneg w2, abs_nonneg c]
  obtain ⟨z, hz, gz, -⟩ := real_step r (w2 * c) bprod
  have e1 : (A r plans).cast none .fp32 .bf16 (.fin v) = .fin w := by
    simp [A, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, hw]
  have e2 : (A r plans).cast (some .fp32) .bf16 .real (.fin w) = .fin w2 := by
    simp [A, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, hw2]
  have e3 : (A r plans).binary (some .fp32) .real .mul (.fin w2) (.fin c) = .fin z := by
    simp [A, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, binaryExact, Ext.mul, hz]
  have z0 : (A r plans).binary (some .fp32) .real .add (.fin z)
      ((A r plans).literal (some .fp32) .real 0) = .fin z := by
    simp [A, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, binaryExact, Ext.add,
      round_zero r (some .fp32) .real, r.exactOn _ _ z gz]
  have zinf : (A r plans).binary (some .fp32) .real .add (.fin z) (A r plans).negInf = .negInf := by
    simp [A, FP.ScalarReduction.algebra, algebraOf, Rounding.apply, binaryExact, Ext.add]
  simp only [scores]
  rw [hv, hc, e1, e2, e3]
  by_cases blk : i.1.val < i.2.1.val
  · simp only [blk, if_true, zinf, ↓reduceIte]
    rfl
  · simp only [blk, if_false, z0, ↓reduceIte, ite_self]

theorem result_eq (r : Rounding) (plans : Plans) (hm : MmaAddZero r)
    (mem : RegionName → Nat → Cell Ext) (good : Good mem) (head : Nat) (hh : head < 16) :
    resultValues (A r plans) (oracle r plans) (supported r plans) Bool.true mem 16 128 head =
      resultValues (A r plans) (oracle r plans) (supported r plans) Bool.false mem 16 128 head := by
  unfold resultValues probabilities
  rw [lane_eq r plans hm mem good head hh]

end
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.CondEquivalent
