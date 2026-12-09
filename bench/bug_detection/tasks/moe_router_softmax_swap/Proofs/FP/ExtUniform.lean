import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.Source
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSourceGraph

/-! `moe_router_softmax_swap` on the rounded-real carrier, in the backend that
never rounds. The router is zero, so every logit is `0`: the sigmoid score of
each expert is `1/2`, the softmax score is `1/128`. Both sides therefore select
experts 0 to 5, with different routing weights. -/
namespace VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section

/-- The common logit of every expert. -/
abbrev shiftedLogit : Ext := .fin 0

abbrev zero : Ext := .fin 0

def routerWord (_i : Nat) : Ext := zero

/-- The routing score of every expert, as a real number. -/
def scoreReal (candidate : Bool) : ℝ := if candidate then 1 / 128 else 1 / 2

def uniformScore (candidate : Bool) : Ext := Ext.fin (scoreReal candidate)

/-- The routing weight of every slot, as a real number. -/
def uniformReal (candidate : Bool) : ℝ :=
  scoreReal candidate / ((∑ _k : Fin 6, scoreReal candidate) + 0.00000000000000000001) * 2.826

def uniformWeight (candidate : Bool) : Ext := Ext.fin (uniformReal candidate)

theorem uniform_weight_difference : uniformReal Bool.false ≠ uniformReal Bool.true := by
  simp only [uniformReal, scoreReal, Bool.false_eq_true, if_false, if_true, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin]
  norm_num

/-- The sigmoid side is the weight of `moe_topk_renorm_skipped`. -/
theorem uniform_false : uniformReal Bool.false = weightReal Bool.false := by
  simp only [uniformReal, scoreReal, weightReal, Bool.false_eq_true, if_false]

abbrev sigmoidRest (rest : Algebra Ext) : Algebra Ext := rest
abbrev model (rest : Algebra Ext) : Algebra Ext := MoETopKRenorm.OnExt.profile rest

end
end VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
