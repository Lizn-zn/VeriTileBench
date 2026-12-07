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
import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.SiluExpansion
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtChoice
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.ExtMatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
/-! The routing weights in the backend that never rounds. Every selected score
is `1/2`; the original divides by the sum of the six selected scores before
scaling, the candidate does not. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6400000
set_option linter.unusedSimpArgs false

/-- The routing weight of every slot on each side, as a real number. -/
def weightReal (candidate : Bool) : ℝ :=
  if candidate then 1 / 2 * 2.826
  else 1 / 2 / ((∑ _k : Fin 6, (1 / 2 : ℝ)) + 0.00000000000000000001) * 2.826

def weight16 (candidate : Bool) : Ext := Ext.fin (weightReal candidate)

theorem constant_top (rest : Algebra Ext) (s : State Ext) (routed : Routed s.mem 6) :
    topValues rest s.mem=fun _=>value32 half32 := by
  funext i
  unfold topValues topValuesWith
  rw [routed.score i.1 i.2.1.val i.2.1.isLt,read_word]
  exact back_load _

theorem probability_word (rest : Algebra Ext) (candidate : Bool) (s : State Ext)
    (routed : Routed s.mem 6) (i : TileIndex [16,6]) :
    normalizedWeight rest candidate s.mem i = value16 (weight16 candidate) := by
  have top : topValuesWith (profile rest) s.mem = fun _ => Ext.fin (1 / 2) := constant_top rest s routed
  have total : back.reduceSum p32 (shape := [16,6]) 1 Bool.true (fun _ => Ext.fin (1 / 2))
      (i.1, 0, PUnit.unit) = Ext.fin (∑ _k : Fin 6, (1 / 2 : ℝ)) :=
    sum_row _ _ _ fun _ => rfl
  have positive : (∑ _k : Fin 6, (1 / 2 : ℝ)) + 0.00000000000000000001 ≠ 0 := by
    simp; norm_num
  unfold normalizedWeight normalizedWeightWith narrowProbability scaledProbability normalizeTop
  rw [top]
  cases candidate
  · simp only [Bool.false_eq_true, if_false, total, back_literal, back_add, back_div _ _ _ _ positive,
      back_mul, back_cast, weight16, weightReal]
  · simp only [if_true, back_literal, back_mul, back_cast, weight16, weightReal]

theorem zero_tile (rest : Algebra Ext) (i : TileIndex [16,2048]) : zerosTile rest i=value16 zero16 := by
  simp only [zerosTile,zerosWith,back_literal,back_cast]

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

/-! The routing weights in the backend that never rounds. Every selected score
is `1/2`; the original divides by the sum of the six selected scores before
scaling, the candidate does not. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6400000
set_option linter.unusedSimpArgs false

theorem zero_literal (rest : Algebra Ext) (precision : Option ComputeDType) :
    (profile rest).literal precision .real 0=value32 zero32 := back_literal _ _ _

/-- The two weights differ. -/
theorem weights_differ : weightReal Bool.false ≠ weightReal Bool.true := by
  simp only [weightReal, Bool.false_eq_true, if_false, if_true, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin]
  norm_num

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

