import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedPublicGrid
import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedWitness

namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
open scoped VeriTile.Spec
noncomputable section

/-- Exact equality of the complete independent head-grid serializations.
All source carry/history branches and actual tagged dot, load and cast slots
are retained by the interpretation of the Legacy term execution. -/
specification equivalence (c : Shape) (scale : ℝ) (storeFlag ifcond : Bool) (R : Rules) :
    original c scale storeFlag ifcond ≡[R] candidate c scale storeFlag ifcond :=
  complete c scale storeFlag ifcond R

#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
