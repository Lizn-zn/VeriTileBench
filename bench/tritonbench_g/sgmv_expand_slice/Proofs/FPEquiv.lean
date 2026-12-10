import bench.tritonbench_g.sgmv_expand_slice.Proofs.RoundedKernelBridge
import bench.tritonbench_g.sgmv_expand_slice.Proofs.RoundedGrid
import bench.tritonbench_g.sgmv_expand_slice.Proofs.RoundedWitness

namespace VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section

/-- The full ordered segment grid, independently serialized within each
segment. All typed operations, including live half-input dot accumulation,
the optional old-output addition and the exterior cell frame, are retained. -/
specification equivalence (starts lengths adapters : MetadataWidth) (add : Bool) (p : KernelArgs)
    (shape : Shape) (segments : List Segment) (R : Rules) :
    original starts lengths adapters add p shape segments ≡[R] candidate starts lengths adapters add p shape segments :=
  equivalence_full_on starts lengths adapters add
    (fun r plans args s=>original_congr r plans starts lengths adapters add args s)
    (fun r plans args s=>candidate_congr r plans starts lengths adapters add args s)
    p shape segments R

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.SgmvExpandSlice.RoundedFP
