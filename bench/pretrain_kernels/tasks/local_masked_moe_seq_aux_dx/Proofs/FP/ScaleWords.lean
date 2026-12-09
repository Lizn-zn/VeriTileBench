import VeriTile.Triton.Core.Ast
import bench.pretrain_kernels.tasks.local_masked_moe_seq_aux_dx.Proofs.FP.GradientWords
import bench.support.FP.PortTable

namespace VeriTile.Bench.PretrainKernels.local_masked_moe_seq_aux_dx.GradientWitness

open VeriTile.Triton

/-- Binary64 reciprocal, scaled reciprocal and square for a clamped
sequence count. Each step uses the spacing of its positive normal binade. -/
def scaleWords (count : Nat) (inverseExponent scaledExponent squareExponent : Int)
    (inverseWord scaledWord squareWord : Float64Bits) : Prop :=
  let inverse := roundNormal inverseExponent (1 / (count : Rat))
  let scaled := roundNormal scaledExponent (inverse * 8)
  let square := roundNormal squareExponent (scaled * scaled)
  inverseWord.decodeRat = some inverse ∧ scaledWord.decodeRat = some scaled ∧
    squareWord.decodeRat = some square

theorem count_one_words :
    scaleWords 1 (-52) (-49) (-46)
      ⟨0x3ff0000000000000⟩ ⟨0x4020000000000000⟩ ⟨0x4050000000000000⟩ := by
  unfold scaleWords
  kernel_decide

theorem count_three_words :
    scaleWords 3 (-54) (-51) (-50)
      ⟨0x3fd5555555555555⟩ ⟨0x4005555555555555⟩ ⟨0x401c71c71c71c71c⟩ := by
  unfold scaleWords
  kernel_decide

theorem count_six_words :
    scaleWords 6 (-55) (-52) (-52)
      ⟨0x3fc5555555555555⟩ ⟨0x3ff5555555555555⟩ ⟨0x3ffc71c71c71c71c⟩ := by
  unfold scaleWords
  kernel_decide

#axiomsClean count_one_words
#axiomsClean count_three_words
#axiomsClean count_six_words

end VeriTile.Bench.PretrainKernels.local_masked_moe_seq_aux_dx.GradientWitness
