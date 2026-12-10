import bench.tritonbench_g.chunk_delta_fwd.Proofs.RoundedGrid
import bench.tritonbench_g.chunk_delta_fwd.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
open VeriTile Triton FP.Structural RoundedExt ChunkDeltaFwd
open scoped VeriTile.Spec
noncomputable section
/-- Equality of the complete rounded original and address-folded programs,
for independently serialized full grids, with no extra numerical condition. -/
specification equivalence (p : Parameters) (R : Rules) : original p ≡[R] candidate p :=
  complete p R

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
