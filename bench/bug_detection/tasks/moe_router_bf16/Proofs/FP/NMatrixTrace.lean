import bench.support.FP.Lemmas.MoERouterBF16.NBase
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
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoERouterBF16.NMatrixTrace
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)

theorem safe_pure_list {α : Type} [Inhabited α] {M : Algebra α}
    {bounds : RegionName → Nat} {code : List ComputeStmt} {s : State α}
    (safe : ∀ stmt ∈ code, ∀ state : State α, Safety.stepSafe M bounds stmt state) :
    Safety.traceSafeList M bounds code s := by
  induction code generalizing s with
  | nil => exact Safety.traceSafeList_nil M bounds s
  | cons stmt rest ih =>
    refine Safety.traceSafeList_cons_intro (safe stmt List.mem_cons_self s) ?_
    intro next _
    apply ih
    intro member seen
    exact safe member (List.mem_cons_of_mem _ seen)


end VeriTile.Triton.FP.MoETopKRenorm.OnN

