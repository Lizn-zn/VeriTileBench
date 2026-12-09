import bench.bug_detection.tasks.attn_qknorm_wrong_dim.Proofs.FP.ExtSource
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.DenseTile
import bench.support.FP.Lemmas.QKNormDimension.ExtModel
set_option autoImplicit false
/-! The attention pair of `attn_qknorm_wrong_dim` run in the backend that keeps
fp32 arithmetic exact and rounds everything else to nearest. The algebra
parameter `rest` is kept so the stage files read as in the word model; every
stage runs `VeriTile.Bench.RoundedExt.Single.back`. -/
namespace VeriTile.Triton.FP.QKNormDimension.Rounded
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section

abbrev Ready (rest : Algebra Ext) := OnExt.Ready (profile rest) (dot rest) (dot_supported rest) 16 128

end
end VeriTile.Triton.FP.QKNormDimension.Rounded

