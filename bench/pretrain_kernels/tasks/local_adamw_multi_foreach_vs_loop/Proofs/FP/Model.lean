import bench.support.FP.DenseTile
namespace VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
open VeriTile Triton
open FP.Structural FP.PointwiseScratch FP.DenseRoundtrip
noncomputable section
set_option maxRecDepth 10000
set_option maxHeartbeats 6000000
set_option linter.unusedSimpArgs false

abbrev model {α : Type} (M : Algebra α) := M

end
end VeriTile.Bench.PretrainKernels.local_adamw_multi_foreach_vs_loop.SourceGraph
