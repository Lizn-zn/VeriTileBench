import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedGrid
import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Whole
open scoped VeriTile.Spec
noncomputable section
specification equivalence (c : Config) (R : Rules) : original c ≡[R] candidate c := complete c R
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
