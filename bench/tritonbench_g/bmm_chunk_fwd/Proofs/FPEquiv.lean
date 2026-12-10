import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedGrid
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open KernelInterface
open scoped VeriTile.Spec
noncomputable section
specification equivalence (p : Parameters) (c : Host.Config) (R : Rules) :
    original p c ≡[R] candidate p c := complete p c R
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
