import VeriTile.Triton.Float.ScalarOpsLaws
import VeriTile.Triton.Float.CastExact.Idempotence

namespace VeriTile.Bench.Lemmas.WgradAccum.SourceGraph.WordResults
open VeriTile Triton FP

theorem cast_round {f : Format} (q : Rat) (sign : Bool) :
    FP.cast f .ieeeValue (FP.round f .ieeeValue q sign) = FP.round f .ieeeValue q sign :=
  CastExact.cast_same_of_not_nan _ (BitValueRoundClassification.round_not_nan f q sign)

/-- Arithmetic results already have canonical NaNs. Re-reading the same format
does not require a finite-input assumption. -/
theorem cast_mul {f : Format} (x y : Value f) :
    FP.cast f .ieeeValue (FP.mul .ieeeValue x y) = FP.mul .ieeeValue x y := by
  cases hx : x.decode <;> cases hy : y.decode <;>
    simp only [FP.mul,CastExact.prepare_ieee,hx,hy]
  all_goals (try split_ifs) <;> simp only [CastExact.cast_qNaN,CastExact.cast_infinity,cast_round]

theorem mul_result_one {f : Format} (x y : Value f) :
    FP.mul .ieeeValue (FP.mul .ieeeValue x y) (ScalarOpsLaws.one f) =
      FP.mul .ieeeValue x y := by
  rw [ScalarOpsLaws.mul_one_cast,cast_mul]

theorem mul_cast_one {src : Format} (dst : Format) (x : Value src) :
    FP.mul .ieeeValue (FP.cast dst .ieeeValue x) (ScalarOpsLaws.one dst) =
      FP.cast dst .ieeeValue x := by
  rw [ScalarOpsLaws.mul_one_cast,CastExact.cast_idempotent]

#axiomsClean cast_round
#axiomsClean cast_mul
#axiomsClean mul_result_one
#axiomsClean mul_cast_one
end VeriTile.Bench.Lemmas.WgradAccum.SourceGraph.WordResults
