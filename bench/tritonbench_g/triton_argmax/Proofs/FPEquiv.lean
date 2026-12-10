import bench.tritonbench_g.triton_argmax.Proofs.RoundedDimensionPublic
import bench.tritonbench_g.triton_argmax.Proofs.RoundedDimensionWitness
import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalGap
import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalPublic
import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalWitness
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
open scoped VeriTile.Spec
noncomputable section

specification equivalenceDimension (c : DimConfig) (index64 : Bool) (R : Rules) :
    originalDimension c index64 ≡[R] candidateDimension c index64 :=
  completeDimension c index64 R

specification equivalenceGlobal (g : GlobalCall) (R : Rules) :
    originalGlobal g ≡[R] candidateGlobal g :=
  completeGlobal g R

#axiomsClean equivalenceDimension
#axiomsClean equivalenceGlobal
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
