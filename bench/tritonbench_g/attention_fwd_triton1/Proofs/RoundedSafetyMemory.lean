import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedSafetyCore
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem load_safe_map (r : Rounding) (p : Plans) (m n : Nat) (ptr value : String) (axes : List Nat) :
    StepSafeMap r p (Program.load m n ptr value axes) := by
  intro bounds s h
  simpa [Program.load,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold,evalOp_unfold,mapValue] using h

theorem store_safe_map (r : Rounding) (p : Plans) (m n : Nat) (ptr value : String) (axes : List Nat) :
    StepSafeMap r p (Program.store m n ptr value axes) := by
  intro bounds s h
  simpa [Program.store,Program.comp,Program.cast,Program.ref,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold,evalOp_unfold,mapValue] using h

#axiomsClean store_safe_map
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
