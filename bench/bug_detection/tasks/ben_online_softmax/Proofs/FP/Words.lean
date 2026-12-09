import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words

namespace VeriTile.Triton.FP.OnlineSoftmax
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section

abbrev sample16 := FP.Value.ofBits .bf16 0x3f02
abbrev sample32 := FP.Value.ofBits .fp32 0x3f020000
abbrev three := FP.Value.ofBits .fp32 0x40400000
abbrev third := FP.Value.ofBits .fp32 0x3eaaaaab
abbrev third16 := FP.Value.ofBits .bf16 0x3eab
abbrev thirdRounded := FP.Value.ofBits .fp32 0x3eab0000

theorem sample_widen : FP.cast .fp32 .ieeeValue sample16=sample32 := by decide +kernel
theorem third_div : FP.div .ieeeValue one32 three=third := by decide +kernel
theorem round_probability : FP.cast .bf16 .ieeeValue third=third16 := by decide +kernel
theorem probability_widen : FP.cast .fp32 .ieeeValue third16=thirdRounded := by decide +kernel

theorem online_write : FP.cast .bf16 .ieeeValue (FP.div .ieeeValue sample32 three)=
    FP.Value.ofBits .bf16 0x3e2d := by decide +kernel

theorem materialized_write : FP.cast .bf16 .ieeeValue (FP.mul .ieeeValue thirdRounded sample32)=
    FP.Value.ofBits .bf16 0x3e2e := by decide +kernel

theorem fp32_dot_write : FP.cast .bf16 .ieeeValue (FP.mul .ieeeValue third sample32)=
    FP.Value.ofBits .bf16 0x3e2d := by decide +kernel

theorem pad_one (k : Nat) :
    FP.mul .ieeeValue (if k<3 then one32 else zero32)
      (if k=0 then sample32 else zero32) =
      (if k=0 then sample32 else zero32) := by
  rcases eq_or_ne k 0 with rfl|other
  · decide +kernel
  · by_cases h : k<3 <;> simp only [other,if_false,h,if_pos,if_neg] <;> decide +kernel

#axiomsClean pad_one
#axiomsClean online_write
#axiomsClean materialized_write
#axiomsClean fp32_dot_write
end
end VeriTile.Triton.FP.OnlineSoftmax
