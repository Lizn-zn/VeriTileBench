import bench.tritonbench_g.bmm_optimized.FPEquiv
import bench.tritonbench_g.bmm_optimized.Proofs.LegacyFPEquiv

namespace VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt BmmOptimized Source Execution
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums
/-- Only the initial zero is used in the legacy integer prefix helper. -/
def zeroScalar : Scalar Ext := ⟨.fin 0, fun _ _ carry=>carry⟩
@[simp] theorem literal_zero (r : Rounding) (plans : Plans) (q : Option ComputeDType) (d : FloatDType) :
    (model r plans).literal q d 0=.fin 0 := r.round_none_zero q d
@[simp] theorem load_zero (r : Rounding) (plans : Plans) :
    (model r plans).fp32Load (.fin 0)=.fin 0 := r.round_none_zero _ _

#axiomsClean literal_zero
#axiomsClean load_zero
end
end VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
