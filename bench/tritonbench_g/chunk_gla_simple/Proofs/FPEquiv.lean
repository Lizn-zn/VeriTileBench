import bench.tritonbench_g.chunk_gla_simple.Proofs.RoundedGrid
import bench.tritonbench_g.chunk_gla_simple.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP
open VeriTile Triton Host
open scoped VeriTile.Spec
noncomputable section

/-- The selected complete simple-GLA grid, with independent serializations,
actual rounded FP32 loads, all K tails, and the full output/frame. -/
specification equivalence (c : Shape) (scale : ℝ) (R : Rules) :
    original c scale ≡[R] candidate c scale := complete c scale R

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP
