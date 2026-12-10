import bench.tritonbench_g.attention_fwd_triton2.Proofs.RoundedGrid
import bench.tritonbench_g.attention_fwd_triton2.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.AttentionFwdTriton2.RoundedFP
open VeriTile Triton Whole001 Source
open scoped VeriTile.Spec
noncomputable section

/-- The two independently serialized full grids of the selected FP32/FP16/BF16
attention source, with only the signed row-base index changed to a shift. -/
specification equivalence (p : Parameters) (R : Rules) : original p ≡[R] candidate p := complete p R

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.AttentionFwdTriton2.RoundedFP
