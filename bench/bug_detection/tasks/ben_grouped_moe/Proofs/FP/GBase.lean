import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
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
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety

/-! The MoE kernels on the rounded-real carrier, in the backend that keeps fp32
arithmetic exact and rounds everything else to nearest. The files `N*.lean` of
this directory repeat the staged execution of `moe_topk_renorm_skipped` with
that backend. The names of the word constants are kept and denote extended
reals. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single (back f8 f24 N)
open VeriTile.Bench.Nearest
noncomputable section
set_option linter.unusedSimpArgs false

abbrev p32 : Option ComputeDType := some .fp32

/-- The backend of every stage. The argument is kept so that the staged
statements read as in the word-level proof. -/
abbrev profile (_rest : Algebra Ext) : Algebra Ext := back

abbrev value16 (x : Ext) : Ext := x
abbrev value32 (x : Ext) : Ext := x
abbrev zero16 : Ext := .fin 0
abbrev one16 : Ext := .fin 1
abbrev zero32 : Ext := .fin 0
abbrev one32 : Ext := .fin 1
abbrev half32 : Ext := .fin (1 / 2)
abbrev inf32 : Ext := .negInf

def dot16 (_rest : Algebra Ext) {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]) :
    Values Ext .real [m,n] := VeriTile.Bench.RoundedExt.Single.dot a b

def dot32 {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) :
    Values Ext .real [m,n] := VeriTile.Bench.Lemmas.FlashAttentionAccum.Rounded.dot32 a b

theorem dot16_available (rest : Algebra Ext) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]) :
    (profile rest).dotTyped p .bf16 .bf16 .fp32 {} (batch:=[]) a b=some (dot16 rest a b) :=
  VeriTile.Bench.RoundedExt.Single.dot_supported p a b

theorem dot32_available (rest : Algebra Ext) {m k n : Nat}
    (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) :
    (profile rest).dot p32 (batch:=[]) a b=some (dot32 a b) :=
  VeriTile.Bench.Lemmas.FlashAttentionAccum.Rounded.ok32 a b

/-- A bf16 product whose only nonzero term is the first one. -/
theorem dot16_first (rest : Algebra Ext) {m k n : Nat} (a : Values Ext .bf16 [m,k+1]) (b : Values Ext .bf16 [k+1,n])
    (i : Fin m) (j : Fin n) (f g : Fin (k+1) → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (g t))
    (rep : nearestIn ⟨24, 127, -150⟩ (f 0 * g 0) = .fin (f 0 * g 0)) (zero : ∀ t : Fin k, f t.succ * g t.succ = 0) :
    dot16 rest a b (i,j,PUnit.unit) = Ext.fin (f 0 * g 0) :=
  VeriTile.Bench.RoundedExt.Single.dot_first a b i j f g ha hb rep zero

/-- A bf16 product all of whose terms are zero. -/
theorem dot16_zero (rest : Algebra Ext) {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n])
    (i : Fin m) (j : Fin n) (f g : Fin k → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (g t))
    (zero : ∀ t, f t * g t = 0) :
    dot16 rest a b (i,j,PUnit.unit) = Ext.fin 0 :=
  VeriTile.Bench.RoundedExt.Single.dot_zero a b i j f g ha hb zero

/-- An fp32 product all of whose terms are zero, with TF32-representable factors. -/
theorem dot32_zero {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n])
    (i : Fin m) (j : Fin n) (f : Fin k → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin 0)
    (rx : ∀ t, nearestIn ⟨11, 127, -150⟩ (f t) = Ext.fin (f t)) :
    dot32 a b (i,j,PUnit.unit) = Ext.fin 0 := by
  have h := VeriTile.Bench.Lemmas.FlashAttentionAccum.Rounded.dot32_const a b i j f (fun _ => 0) 0 ha hb rx
    (fun _ => VeriTile.Bench.RoundedExt.Single.nearestIn_zero _) (fun _ => mul_zero _)
    (fun m _ => by rw [mul_zero]; exact VeriTile.Bench.RoundedExt.Single.nearestIn_zero _)
  rw [mul_zero] at h
  exact h

/-- The logistic function as the backend computes it at fp32: the exponential
is a library call rounded to fp32, the sum and the quotient are exact. -/
theorem back_sigmoid (x e : ℝ) (he : nearestIn f24 ((2 : ℝ) ^ (-(x * 1.4426950408889634))) = Ext.fin e)
    (pos : 1 + e ≠ 0) : back.unary p32 .sigmoid (.fin x) = .fin (1 / (1 + e)) := by
  simp [back, FP.ScalarReduction.algebra, algebraOf, sigmoidOf, expOf, expSingle, format, Rounding.apply,
    nearestExactSingle, exactSingle, arith, nearest, kindFormat, Ext.mul, Ext.neg, he, Ext.add, Ext.div, pos]

theorem sigmoid_zero (rest : Algebra Ext) :
    (profile rest).unary p32 .sigmoid (value32 zero32)=value32 half32 := by
  have h := back_sigmoid 0 1 (by rw [zero_mul, neg_zero, Real.rpow_zero]; exact Single.one24) (by norm_num)
  rw [h]; norm_num

/-- The expert chosen at a slot: expert 5 first, then experts `0, 1, 2, 3, 4`. -/
def pick (slot : Nat) : Nat := if slot = 0 then 5 else slot - 1

/-- The score chosen at a slot: `1` for expert 5, `1/2` for the others. -/
def topReal (slot : Nat) : ℝ := if slot = 0 then 1 else 1 / 2

def topWord (slot : Nat) : Ext := Ext.fin (topReal slot)

/-- Row of routing scores after `slot` selections: expert 5 scores `1`, every
other expert `1/2`, and the selected experts are masked with `-∞`. -/
def routeWord (slot : Nat) (col : Fin 128) : Ext :=
  if col.val = 5 then (if slot = 0 then one32 else inf32)
  else if col.val + 1 < slot then inf32 else half32

open VeriTile.Bench.Lemmas.FlashAttentionAccum.Rounded (fuse fuse_rep dot32_chain) in
/-- An fp32 product whose only nonzero term is the first one. -/
theorem dot32_first {m k n : Nat} (a : Values Ext .real [m,k+1]) (b : Values Ext .real [k+1,n])
    (i : Fin m) (j : Fin n) (f g : Fin (k+1) → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (g t))
    (rx : ∀ t, nearestIn ⟨11, 127, -150⟩ (f t) = Ext.fin (f t))
    (ry : ∀ t, nearestIn ⟨11, 127, -150⟩ (g t) = Ext.fin (g t))
    (zero : ∀ t : Fin k, f t.succ * g t.succ = 0)
    (rep : nearestIn f24 (f 0 * g 0) = Ext.fin (f 0 * g 0)) :
    dot32 a b (i,j,PUnit.unit) = Ext.fin (f 0 * g 0) := by
  have tail : ∀ (l : List (Fin k)) (d : ℝ), nearestIn f24 d = Ext.fin d →
      (l.map Fin.succ).foldl (fun acc t => fuse (a (i,t,PUnit.unit)) (b (t,j,PUnit.unit)) acc) (Ext.fin d) =
        Ext.fin d := by
    intro l
    induction l with
    | nil => intro d _; rfl
    | cons t ts ih =>
      intro d hd
      rw [List.map_cons, List.foldl_cons, ha, hb,
        fuse_rep _ _ _ (rx _) (ry _) (by rw [zero t, add_zero]; exact hd), zero t, add_zero]
      exact ih d hd
  show VeriTile.Bench.Lemmas.FlashAttentionAccum.Rounded.dot32 a b (i,j,PUnit.unit) = _
  rw [dot32_chain, List.finRange_succ, List.foldl_cons, ha, hb, fuse_rep _ _ _ (rx _) (ry _)
      (by rw [zero_add]; exact rep), zero_add]
  exact tail _ _ rep

-- The staged proofs compare states by reflexivity; the products must stay folded there.
attribute [irreducible] dot16 dot32

end
end VeriTile.Triton.FP.GroupedMoE.OnG
