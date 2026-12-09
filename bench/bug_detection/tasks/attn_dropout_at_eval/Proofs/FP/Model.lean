import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
namespace VeriTile.Bench.BugDetection.attn_dropout_at_eval.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
abbrev Carrier := VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph.Carrier
abbrev value16 := VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph.value16
abbrev value32 := VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph.value32
abbrev model := VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph.model
abbrev dot_supported := @VeriTile.Bench.Lemmas.CausalMaskAttention.SourceGraph.dot_supported
end
end VeriTile.Bench.BugDetection.attn_dropout_at_eval.SourceGraph
