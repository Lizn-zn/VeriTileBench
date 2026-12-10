import bench.tritonbench_g.iv_dependent_matmul.Proofs.RoundedPublic
import bench.tritonbench_g.iv_dependent_matmul.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.TritonBenchG.IvDependentMatmul FPValue Kernels
open scoped VeriTile.Spec
noncomputable section
specification equivalence (g : Kernel.Geometry) (schedule : Schedule) (R : Rules) :
    original g schedule ≡[R] candidate g schedule :=
  complete g schedule R
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.IvDependentMatmulDotShape.RoundedFP
