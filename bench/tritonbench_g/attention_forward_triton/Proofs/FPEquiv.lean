import bench.tritonbench_g.attention_forward_triton.Proofs.RoundedGrid
import bench.tritonbench_g.attention_forward_triton.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
open VeriTile Triton Source
open scoped VeriTile.Spec
noncomputable section

/-- Complete independent launch serializations of the actual FP32/FP16
attention source and its invariant head-mask hoist. -/
specification equivalence (p : Parameters) (R : Rules) : original p ≡[R] candidate p :=
  complete p R

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
