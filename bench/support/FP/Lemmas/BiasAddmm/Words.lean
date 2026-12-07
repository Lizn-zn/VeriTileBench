import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import bench.support.FP.Lemmas.BiasAddmm.Model
set_option autoImplicit false
namespace VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000

theorem fold_fixed {α β : Type} (f : α → β → α) (a : α) (xs : List β)
    (fixed : ∀ x∈xs, f a x=a) : xs.foldl f a=a := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    rw [List.foldl_cons,fixed x (by simp)]
    exact ih (fun y hy=>fixed y (by simp [hy]))

#axiomsClean fold_fixed
end
end VeriTile.Bench.Lemmas.BiasAddmm.SourceGraph

