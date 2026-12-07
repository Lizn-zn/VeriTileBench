import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NProbabilityTrace
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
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
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoERouterBF16.NProbabilityWords
set_option autoImplicit false
/-! The routing weights in the backend that rounds to nearest. Every selected
score is `1/2`. The original normalises and scales in fp32 and rounds once to
bf16, which gives `241/512`. The bf16 candidate of `moe_router_bf16` rounds the
quotient and the scale separately and gets `121/256`. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single
open VeriTile.Bench.Nearest
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 6400000
set_option linter.unusedSimpArgs false

/-- The routing weight of every slot: `241/512` in the original kernel and
`121/256` in the bf16 candidate of `moe_router_bf16`. -/
def weightReal (candidate : Bool) : ℝ := if candidate then 121 / 256 else 241 / 512

def weight16 (candidate : Bool) : Ext := Ext.fin (weightReal candidate)

/-- The original weight before its only rounding. -/
def exactWeight : ℝ := 1 / 2 / ((∑ _k : Fin 6, (1 / 2 : ℝ)) + 0.00000000000000000001) * 2.826

theorem exact_weight : nearestIn f8 exactWeight = Ext.fin (241 / 512) := by
  have value : exactWeight = 1 / 2 / (3 + 0.00000000000000000001) * 2.826 := by
    simp only [exactWeight, Finset.sum_const, Finset.card_univ, Fintype.card_fin]; norm_num
  have two : (2 : ℝ) ^ (-9 : ℤ) = 1 / 512 := by norm_num
  have h := near8_at (-2) 241 (x := exactWeight) (by norm_num) (by norm_num)
    (by rw [value]; norm_num) (by rw [value]; norm_num)
    (by rw [value, show ((-2 : ℤ) - 7) = -9 by norm_num, two, abs_lt]; constructor <;> norm_num)
  rw [h, show ((-2 : ℤ) - 7) = -9 by norm_num, two]; norm_num

theorem constant_top (rest : Algebra Ext) (s : State Ext) (routed : Routed s.mem 6) :
    topValues rest s.mem=fun _=>value32 half32 := by
  funext i
  unfold topValues topValuesWith
  rw [routed.score i.1 i.2.1.val i.2.1.isLt,read_word]
  exact (back_load _).trans (near24 1 (-1) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num))

theorem probability_word (rest : Algebra Ext) (s : State Ext)
    (routed : Routed s.mem 6) (i : TileIndex [16,6]) :
    normalizedWeight rest Bool.false s.mem i = value16 (weight16 Bool.false) := by
  have top : topValuesWith (profile rest) s.mem = fun _ => Ext.fin (1 / 2) := constant_top rest s routed
  have total : back.reduceSum p32 (shape := [16,6]) 1 Bool.true (fun _ => Ext.fin (1 / 2))
      (i.1, 0, PUnit.unit) = Ext.fin (∑ _k : Fin 6, (1 / 2 : ℝ)) :=
    sum_row _ _ _ fun _ => rfl
  have positive : (∑ _k : Fin 6, (1 / 2 : ℝ)) + 0.00000000000000000001 ≠ 0 := by
    simp; norm_num
  unfold normalizedWeight normalizedWeightWith narrowProbability scaledProbability normalizeTop
  rw [top]
  simp only [Bool.false_eq_true, if_false, total, back_literal, back_add, back_div _ _ positive,
    back_mul, back_cast16]
  exact exact_weight.trans (by simp [weight16, weightReal])

theorem zero_tile (rest : Algebra Ext) (i : TileIndex [16,2048]) : zerosTile rest i=value16 zero16 := by
  simp only [zerosTile,zerosWith]
  rw [zero_literal, back_cast16, nearestIn_zero]

/-- The two weights differ. -/
theorem weights_differ : weightReal Bool.false ≠ weightReal Bool.true := by
  simp only [weightReal, Bool.false_eq_true, if_false, if_true]
  norm_num

end
end VeriTile.Triton.FP.MoETopKRenorm.OnN

