import bench.tritonbench_g.triton_argmax.Proofs.RoundedDimensionPublic
import bench.tritonbench_g.triton_argmax.Proofs.RoundedDimensionWitness
import bench.tritonbench_g.triton_argmax.Proofs.RoundedGlobalGap
namespace VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.TritonArgmax Source
open scoped VeriTile.Spec
noncomputable section

specification equivalenceDimension (c : DimConfig) (index64 : Bool) (R : Rules) :
    originalDimension c index64 ≡[R] candidateDimension c index64 :=
  completeDimension c index64 R

#axiomsClean equivalenceDimension
end
end VeriTile.Bench.Repairs.TritonArgmaxNanFirst.RoundedFP
