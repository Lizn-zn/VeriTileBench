import bench.support.FP.AuxLossBackward

/-! Launch shapes satisfy the auxiliary-loss normalisation condition. -/
namespace VeriTile.Bench.Lemmas.MoEAuxGradient
open VeriTile Triton

theorem normalized_512_128_65536 : FP.AuxLossBackward.Normalized 512 128 65536 := by
  intro i
  have h := i.isLt
  omega

theorem normalized_513_128_65664 : FP.AuxLossBackward.Normalized 513 128 65664 := by
  intro i
  have h := i.isLt
  omega

theorem normalized_4096_2048_8388608 : FP.AuxLossBackward.Normalized 4096 2048 8388608 := by
  intro i
  have hi := i.isLt
  omega

#axiomsClean normalized_512_128_65536
#axiomsClean normalized_513_128_65664
#axiomsClean normalized_4096_2048_8388608
end VeriTile.Bench.Lemmas.MoEAuxGradient
