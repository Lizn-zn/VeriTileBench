import bench.tritonbench_g.mixed_sparse_attention.Proofs.RoundedPublic
import bench.tritonbench_g.mixed_sparse_attention.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open Whole002 Source Whole Checked
open scoped VeriTile.Spec
noncomputable section

specification equivalence (c : Config) (caps : Fin (KernelIO.inputs c).length→Nat) (R : Rules) :
    original c caps ≡[R] candidate c caps :=
  complete c caps R

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.MixedSparseAttention.RoundedFP
