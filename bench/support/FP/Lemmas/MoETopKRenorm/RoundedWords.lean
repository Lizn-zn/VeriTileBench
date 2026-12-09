import bench.support.FP.Lemmas.MoETopKRenorm.Rounded
import bench.support.FP.Lemmas.MoEPacked.NWords
import bench.support.FP.Lemmas.MoERouterBF16.NInputs

/-! Boundedness of the fixed router words (`OnN` profile) used by the MoE tasks. -/
namespace VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded
open VeriTile Triton FP.Structural VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single
open VeriTile.Triton.FP.MoEPacked
open VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 zero16 one16 xWord singleWord)

theorem bounded_single_onN (w : Ext) (bw : Bounded w) (off : Nat) : Bounded (singleWord w off) := by
  unfold singleWord; split_ifs
  · exact bw
  · exact bounded_zero

theorem bounded_x_onN (off : Nat) : Bounded (xWord off) := by
  unfold xWord; split_ifs
  · exact bounded_one
  · exact bounded_zero

theorem bounded_down : Bounded downWord := ⟨179/128, rfl, by norm_num [standardBound]⟩

#axiomsClean bounded_single_onN
#axiomsClean bounded_x_onN
#axiomsClean bounded_down
end VeriTile.Bench.Lemmas.MoETopKRenorm.Rounded
