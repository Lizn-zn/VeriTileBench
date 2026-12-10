import bench.tritonbench_g.fast_rms_layernorm.Proofs.RoundedGrid
import bench.tritonbench_g.fast_rms_layernorm.Proofs.RoundedWitness
namespace VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
specification equivalence (h : Call) (backward : Bool) (eps : Ext) (R : Rules) :
    original h backward eps ≡[R] candidate h backward eps := complete h backward eps R
#axiomsClean equivalence
end
end VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
