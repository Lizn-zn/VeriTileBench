import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages


import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.BiasAddmm.Model



/-! The `ben_scale_in_gemm` pair run in the backend that keeps fp32 arithmetic
exact and rounds everything else to nearest. The algebra parameter `rest` is
kept so the stage files read as in the word model; every stage runs
`VeriTile.Bench.RoundedExt.Single.back`. -/
namespace VeriTile.Triton.FP.ScaleInGemm.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section

def model (_rest : Algebra Ext) : Algebra Ext := VeriTile.Bench.RoundedExt.Single.back

def dotOracle (_rest : Algebra Ext) : OnExt.DotOracle := VeriTile.Bench.RoundedExt.Single.dot

theorem dot_support (rest : Algebra Ext) : OnExt.DotSupport (model rest) (dotOracle rest) :=
  fun p _ _ _ a b => VeriTile.Bench.RoundedExt.Single.dot_supported p a b

end
end VeriTile.Triton.FP.ScaleInGemm.Rounded
