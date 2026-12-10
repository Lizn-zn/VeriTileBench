import bench.tritonbench_g.fused_recurrent_hgrn.Proofs.RoundedGrid
import bench.tritonbench_g.fused_recurrent_hgrn.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.FusedRecurrentHgrn.RoundedFP
open VeriTile Triton
open scoped VeriTile.Spec
noncomputable section
/-- Both complete grids, all optional branches, independent orders within each
phase, and the actual rounded load, carry and store precision. -/
specification equivalence (BH T D BDF BDB : Nat) (U S V : Bool) (R : Rules) :
    original BH T D BDF BDB U S V ≡[R] candidate BH T D BDF BDB U S V :=
  Actual.complete BH T D BDF BDB U S V R
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.FusedRecurrentHgrn.RoundedFP
