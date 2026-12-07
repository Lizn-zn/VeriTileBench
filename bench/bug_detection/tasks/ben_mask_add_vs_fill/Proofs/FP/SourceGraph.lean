import bench.bug_detection.tasks.ben_mask_add_vs_fill.Proofs.FP.Witness
import bench.support.FP.Lemmas.EmbeddingOneHot.SourceGraph
namespace VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph
open VeriTile.Bench.Lemmas.MaskFill VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile Triton FP.Structural
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false
open scoped VeriTile.Spec

theorem output_distinct : Cell.mk .bf16 (value16 nan16)≠Cell.mk .bf16 (value16 one16) := by
  intro equal
  have words := congrArg (fun c : Cell Carrier=>(Cell.read .bf16 c).1.bits.toNat) equal
  change 0x7fc0=0x3f80 at words
  omega
#axiomsClean output_distinct

end
end VeriTile.Bench.BugDetection.ben_mask_add_vs_fill.SourceGraph
