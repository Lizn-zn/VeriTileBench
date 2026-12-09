import bench.tritonbench_g.layer_norm_liger.Proofs.WholeCheck
import bench.tritonbench_g.layer_norm_liger.Proofs.PublicReturn
import bench.tritonbench_g.layer_norm_liger.Proofs.NativeLaws
namespace VeriTile.Bench.Repairs.LayerNormLiger.PublicReader
open VeriTile.Triton FP.Structural
open VeriTile.Bench.TritonBenchG.TokenAttnReduceV.FPStages (withSum softwareSum)
open Logical
noncomputable section
set_option maxHeartbeats 5000000
set_option maxRecDepth 24000

alias returned_logical := VeriTile.Bench.Repairs.LayerNormLiger.Public.roundtrip

theorem returned_software_bits [Inhabited (FP.Value .fp32)] (rest : Algebra (FP.Value .fp32))
    (cfg : FP.Config) (literal : ℝ → FP.Value .fp32) (rsqrt : FP.Value .fp32 → FP.Value .fp32)
    (fp : Forward.Parameters) (bp : Backward.Parameters) (rows programs : Nat)
    (pw pb : ReductionPlan.Plan programs) (dw db : RegionName) (shape : List Nat)
    (s : State (FP.Value .fp32)) :
    Host.forwardBackward (Forward.software rest cfg literal rsqrt) (softwareSum cfg) (Host.scalarFP32 cfg)
      fp bp rows programs pw pb dw db shape s=
      some (Host.finish (Host.scalarFP32 cfg) bp programs pw pb dw db shape
        (Grid.reference (ClosedFP.backwardReference cfg literal bp)
          (Grid.reference (ClosedFP.forwardReference cfg literal rsqrt fp) s rows) programs)) :=
  Host.forwardBackward_bits rest cfg literal rsqrt fp bp rows programs pw pb dw db shape s

alias returned_selected_plan_bits := VeriTile.Bench.Repairs.LayerNormLiger.NativePlan.complete_bits

alias selected_reduction_logical := VeriTile.Bench.Repairs.LayerNormLiger.NativePlan.reduction_ideal

alias selected_scalar_logical := VeriTile.Bench.Repairs.LayerNormLiger.NativePlan.binary_ideal

#axiomsClean returned_logical
#axiomsClean returned_software_bits
#axiomsClean returned_selected_plan_bits
#axiomsClean selected_reduction_logical
#axiomsClean selected_scalar_logical
#specNonCircular Public.Correct avoiding [Forward.kernel,Backward.kernel,Forward.reference,Backward.reference,
  Grid.reference,Host.backward,Host.forwardBackward]
#specNonCircular Host.axisSum avoiding [Logical.dx,Logical.dw,Logical.db,Forward.kernel,Backward.kernel]
#specNonCircular Host.finish avoiding [Logical.dx,Logical.dw,Logical.db,Forward.kernel,Backward.kernel]
#specNonCircular NativePlan.Expr.eval avoiding [Forward.kernel,Backward.kernel,Forward.reference,Backward.reference]
#specNonCircular NativePlan.binary avoiding [Forward.kernel,Backward.kernel,Forward.reference,Backward.reference]
#auditStmt returned_logical
#auditStmt returned_selected_plan_bits
end
end VeriTile.Bench.Repairs.LayerNormLiger.PublicReader
