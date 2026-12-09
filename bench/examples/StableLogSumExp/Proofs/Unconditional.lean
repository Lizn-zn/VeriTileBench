import bench.examples.StableLogSumExp.Proofs.UnconditionalModel

/-! Scalar formula obtained by dropping the log fallbacks. Its operand guards
use their FP32 meanings. The concrete singleton execution and the numerical
model certificate are separate obligations. -/
namespace VeriTile.Bench.Examples.StableLogSumExpUnconditional
open VeriTile Triton FP.Structural FP.Guarded
open StableLogSumExpFPContract

/-- Both exponential rule tables include scalar ADD-ASSOC. The singleton
execution uses an exact FP32 backend, which violates this rule on finite words. -/
theorem witness_excludes_exponential (R : FP.Exponential.Rules) :
    ¬ Models R.assumptions Model.algebra strictDomain := by
  intro hM
  let big := FP.Value.ofBits .fp32 0x4b800000
  have hb : strictDomain .finite big := by
    change big.toRat?.isSome = Bool.true
    decide +kernel
  have hu : strictDomain .finite Model.one := by
    change Model.one.toRat?.isSome = Bool.true
    decide +kernel
  have assoc := FP.ScalarArithmetic.add_assoc R.arithmetic Model.algebra strictDomain
    (FP.Exponential.arithmetic_models R _ _ hM) Model.initial big Model.one Model.one hb hu hu
  have different : FP.add .ieeeValue (FP.add .ieeeValue big Model.one) Model.one ≠
      FP.add .ieeeValue big (FP.add .ieeeValue Model.one Model.one) := by decide +kernel
  exact different assoc

theorem witness_excludes_logsumexp (R : FP.LogSumExp.Rules) :
    ¬ Models R.assumptions Model.algebra strictDomain :=
  fun h => witness_excludes_exponential R.exponential (FP.LogSumExp.exponential_models R _ _ h)

#axiomsClean witness_excludes_exponential
#axiomsClean witness_excludes_logsumexp
end VeriTile.Bench.Examples.StableLogSumExpUnconditional
