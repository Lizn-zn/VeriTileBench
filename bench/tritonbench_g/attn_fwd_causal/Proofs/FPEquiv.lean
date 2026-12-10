import bench.tritonbench_g.attn_fwd_causal.Proofs.RoundedGrid
import bench.tritonbench_g.attn_fwd_causal.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.AttnFwdCausal.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Source
open scoped VeriTile.Spec
noncomputable section
/-- Complete causal attention grid equivalence, for independent actual
serializations and every admitted rounding and shared plan. -/
specification equivalence (p : Parameters) (R : Rules) : original p ≡[R] candidate p :=
  complete p R
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.AttnFwdCausal.RoundedFP
