import bench.support.FP.Lemmas.MaskFill.Words

/-! IEEE facts about the mask words. -/
namespace VeriTile.Bench.Lemmas.MaskFill
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural

/-- Adding `+0` to `+∞` in IEEE binary32 gives `+∞`. -/
theorem zero_add_inf : FP.add .ieeeValue zero32 inf32=inf32 := by decide +kernel

#axiomsClean zero_add_inf
end VeriTile.Bench.Lemmas.MaskFill
