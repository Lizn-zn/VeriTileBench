import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.MaskFill.Words
namespace VeriTile.Bench.BugDetection.attn_window_ignored.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
abbrev Carrier := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.Carrier
abbrev value16 := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.value16
abbrev value32 := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.value32
abbrev model := VeriTile.Bench.Lemmas.MaskFill.SourceGraph.model
abbrev dot_supported := @VeriTile.Bench.Lemmas.MaskFill.SourceGraph.dot_supported
end
end VeriTile.Bench.BugDetection.attn_window_ignored.SourceGraph
