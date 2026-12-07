import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.Words
import bench.bug_detection.tasks.ben_online_softmax.Proofs.FP.Source
import bench.support.FP.DenseTile
import bench.support.FP.Lemmas.OnlineSoftmax.Model
set_option autoImplicit false
namespace VeriTile.Triton.FP.OnlineSoftmax
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph (Carrier value16 value32)
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
noncomputable section
set_option maxRecDepth 12000
set_option maxHeartbeats 5000000

theorem read_written {α : Type} [Inhabited α] (dtype : TileDType) (a : FP.Structural.Value α dtype) :
    (Cell.mk dtype a).read dtype=a := by simp [Cell.read]

end
end VeriTile.Triton.FP.OnlineSoftmax

