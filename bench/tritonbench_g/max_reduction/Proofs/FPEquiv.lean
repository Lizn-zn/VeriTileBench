import bench.tritonbench_g.max_reduction.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.MaxReduction.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

specification equivalence (stage : Stage) (inp ov oi : RegionName) (M N K BM BN p k : Nat) (R : Rules) :
    original stage inp ov oi M N K BM BN p k ≡[R] candidate stage inp ov oi M N K BM BN p k :=
  complete_equivalence stage inp ov oi M N K BM BN p k R

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.MaxReduction.RoundedFP
