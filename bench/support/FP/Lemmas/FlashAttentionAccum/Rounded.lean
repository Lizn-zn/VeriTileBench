import bench.support.FP.Rounded.SingleRows
import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Rounded.Model
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.SiluExpansion
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
set_option autoImplicit false
/-! `attn_fa_bf16_accum` is inequivalent under the rule table. The
counterexample keeps fp32 arithmetic exact and rounds everything else to
nearest. Queries and keys are zero, every value element is `2^14`. In the last
row all `16384` positions get probability `2^-14`, so each key contributes
exactly `1`. The original accumulates in fp32 and stores `16384`. The candidate
accumulates in bf16: once the accumulator reaches `256`, adding one lands on
the midpoint `257` and rounds back to `256`, so it stores `256`. -/
namespace VeriTile.Bench.Lemmas.FlashAttentionAccum.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest


noncomputable section
set_option maxRecDepth 14000
set_option maxHeartbeats 4000000
set_option linter.unusedSimpArgs false

/-! ### The backend's fp32 matrix product -/

abbrev f11w : Format := ⟨11, 127, -150⟩

theorem single_zero : N.round none (some .fp32) .real 0 = Ext.fin 0 := by
  simp [N, nearestExactSingle, exactSingle, arith]

theorem tf32_fin (x : ℝ) :
    N.apply (some .tf32) (some .fp32) .real (Ext.fin x) = nearestIn f11w x := by
  simp [Rounding.apply, N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format, tf32Of]

theorem mma_fin (x : ℝ) :
    N.apply (some .mma) (some .fp32) .real (Ext.fin x) = nearestIn f24 x := by
  simp [Rounding.apply, N, nearestExactSingle, exactSingle, arith, nearest, kindFormat, format]

/-- One accumulation step of the default fp32 product: both inputs are first
converted to TF32, the exact product is added and the sum rounded to fp32. -/
def fuse (x y : Ext) (acc : Ext) : Ext :=
  N.apply (some .mma) (some .fp32) .real
    (acc.add ((N.apply (some .tf32) (some .fp32) .real x).mul (N.apply (some .tf32) (some .fp32) .real y)))

def dot32 {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) :
    Values Ext .real [m,n] :=
  (back.dot (some .fp32) (batch := []) a b).getD fun _ => Ext.nan

theorem ok32 {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) :
    back.dot (some .fp32) (batch := []) a b = some (dot32 a b) := by
  have present : (back.dot (some .fp32) (batch := []) a b).isSome = Bool.true := by
    simp [back, FP.ScalarReduction.algebra, algebraOf, dotSpec, format]
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.mp present
  simp [dot32, hv]

theorem dot32_chain {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n])
    (i : Fin m) (j : Fin n) :
    dot32 a b (i,j,PUnit.unit) = (List.finRange k).foldl
      (fun acc t => fuse (a (i,t,PUnit.unit)) (b (t,j,PUnit.unit)) acc) (Ext.fin 0) := by
  simp [dot32, back, FP.ScalarReduction.algebra, algebraOf, dotSpec, format, floatOf, dotValues,
    dotEntry, plans, single_zero, fuse]

theorem fuse_rep (x y acc : ℝ) (hx : nearestIn f11w x = Ext.fin x) (hy : nearestIn f11w y = Ext.fin y)
    (hs : nearestIn f24 (acc + x * y) = Ext.fin (acc + x * y)) :
    fuse (Ext.fin x) (Ext.fin y) (Ext.fin acc) = Ext.fin (acc + x * y) := by
  simp only [fuse, tf32_fin, hx, hy, Ext.mul, Ext.add]
  rw [mma_fin, hs]

/-- A chain whose products all equal `d` and whose partial sums are representable. -/
theorem chain_const {k : Nat} (x y : Fin k → Ext) (f g : Fin k → ℝ) (d : ℝ)
    (hx : ∀ t, x t = Ext.fin (f t)) (hy : ∀ t, y t = Ext.fin (g t))
    (rx : ∀ t, nearestIn f11w (f t) = Ext.fin (f t)) (ry : ∀ t, nearestIn f11w (g t) = Ext.fin (g t))
    (prod : ∀ t, f t * g t = d) (l : List (Fin k)) (s : ℕ)
    (rep : ∀ m : ℕ, m ≤ s + l.length → nearestIn f24 ((m : ℝ) * d) = Ext.fin ((m : ℝ) * d)) :
    l.foldl (fun acc t => fuse (x t) (y t) acc) (Ext.fin ((s : ℝ) * d)) =
      Ext.fin (((s + l.length : ℕ) : ℝ) * d) := by
  induction l generalizing s with
  | nil => simp
  | cons t ts ih =>
    have e : (s : ℝ) * d + f t * g t = ((s + 1 : ℕ) : ℝ) * d := by rw [prod]; push_cast; ring
    have step : fuse (x t) (y t) (Ext.fin ((s : ℝ) * d)) = Ext.fin (((s + 1 : ℕ) : ℝ) * d) := by
      rw [hx, hy, fuse_rep _ _ _ (rx t) (ry t) (by rw [e]; exact rep _ (by simp only [List.length_cons]; omega)), e]
    rw [List.foldl_cons, step, ih (s + 1) (fun m hm => rep m (by simp only [List.length_cons]; omega))]
    rw [show s + 1 + ts.length = s + (t :: ts).length by simp only [List.length_cons]; omega]

theorem dot32_const {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n])
    (i : Fin m) (j : Fin n) (f g : Fin k → ℝ) (d : ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (g t))
    (rx : ∀ t, nearestIn f11w (f t) = Ext.fin (f t)) (ry : ∀ t, nearestIn f11w (g t) = Ext.fin (g t))
    (prod : ∀ t, f t * g t = d)
    (rep : ∀ m : ℕ, m ≤ k → nearestIn f24 ((m : ℝ) * d) = Ext.fin ((m : ℝ) * d)) :
    dot32 a b (i,j,PUnit.unit) = Ext.fin ((k : ℝ) * d) := by
  have h := chain_const (fun t => a (i,t,PUnit.unit)) (fun t => b (t,j,PUnit.unit)) f g d ha hb rx ry prod
    (List.finRange k) 0 (fun m hm => rep m (by simpa using hm))
  rw [dot32_chain]
  simpa using h

/-! ### The witness -/

/-! ### Scores and probabilities, for any sequence length `n + 1` -/

/-! ### The original stores `16384` -/

/-! ### The candidate stores `256` -/

/-! ### Assembly -/

end
end VeriTile.Bench.Lemmas.FlashAttentionAccum.Rounded

