import bench.tritonbench_g.int8_quantization.Proofs.RoundedGrid
import bench.tritonbench_g.int8_quantization.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision002
open scoped VeriTile.Spec
noncomputable section
specification equivalence (p : Parameters) (R : Rules) : original p ≡[R] candidate p := complete p R
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.Int8Quantization.RoundedFP
