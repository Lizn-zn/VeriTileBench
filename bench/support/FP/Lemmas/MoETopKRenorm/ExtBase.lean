import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety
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
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
/-! The MoE kernels on the rounded-real carrier, in the backend that never
rounds. The files `Ext*.lean` of this directory repeat the staged execution of
the word-level proof with the carrier replaced. The names of the word constants
are kept and now denote extended reals. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section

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
    Values Ext .real [m,n] := VeriTile.Bench.RoundedExt.Exact.dot a b

def dot32 {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) :
    Values Ext .real [m,n] := VeriTile.Bench.RoundedExt.Exact.dot32 none a b

theorem dot16_available (rest : Algebra Ext) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n]) :
    (profile rest).dotTyped p .bf16 .bf16 .fp32 {} (batch:=[]) a b=some (dot16 rest a b) :=
  VeriTile.Bench.RoundedExt.Exact.dot_supported p a b

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Exact in
theorem dot32_any (p : Option ComputeDType) {m k n : Nat} (a : Values Ext .real [m,k])
    (b : Values Ext .real [k,n]) : Exact.dot32 p a b = Exact.dot32 none a b := by
  have zero : ∀ q, exact.round none q .real 0 = Ext.fin 0 := fun _ => rfl
  funext i
  rcases p with _ | c
  · rfl
  · cases c <;>
      simp [Exact.dot32, back, FP.ScalarReduction.algebra, algebraOf, dotSpec, format, dotValues, dotEntry,
        plans, apply_exact, zero]

theorem dot32_available (rest : Algebra Ext) (p : Option ComputeDType) {m k n : Nat}
    (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n]) :
    (profile rest).dot p (batch:=[]) a b=some (dot32 a b) :=
  (VeriTile.Bench.RoundedExt.Exact.dot32_supported p a b).trans (congrArg some (dot32_any p a b))

theorem dot16_fin (rest : Algebra Ext) {m k n : Nat} (a : Values Ext .bf16 [m,k]) (b : Values Ext .bf16 [k,n])
    (i : Fin m) (j : Fin n) (f g : Fin k → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (g t)) :
    dot16 rest a b (i,j,PUnit.unit) = Ext.fin (∑ t, f t * g t) :=
  VeriTile.Bench.RoundedExt.Exact.dot_fin a b i j f g ha hb

theorem dot32_fin {m k n : Nat} (a : Values Ext .real [m,k]) (b : Values Ext .real [k,n])
    (i : Fin m) (j : Fin n) (f g : Fin k → ℝ)
    (ha : ∀ t, a (i,t,PUnit.unit) = Ext.fin (f t)) (hb : ∀ t, b (t,j,PUnit.unit) = Ext.fin (g t)) :
    dot32 a b (i,j,PUnit.unit) = Ext.fin (∑ t, f t * g t) :=
  VeriTile.Bench.RoundedExt.Exact.dot32_fin none a b i j f g ha hb

theorem sigmoid_zero (rest : Algebra Ext) :
    (profile rest).unary p32 .sigmoid (value32 zero32)=value32 half32 :=
  VeriTile.Bench.RoundedExt.Exact.back_sigmoid_zero

/-- Row of routing scores after `slot` selections: the selected experts are
masked with `-∞`, every other expert still has score `1/2`. -/
def routeWord (slot : Nat) (col : Fin 128) : Ext := if col.val<slot then inf32 else half32

-- The staged proofs compare states by reflexivity; the products must stay folded there.
attribute [irreducible] dot16 dot32

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

