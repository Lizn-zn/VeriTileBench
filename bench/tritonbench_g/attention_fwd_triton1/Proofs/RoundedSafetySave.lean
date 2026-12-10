import bench.tritonbench_g.attention_fwd_triton1.Proofs.RoundedSafetyPure
namespace VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open AttentionFwdTriton1.Whole001
noncomputable section
set_option maxHeartbeats 2000000
set_option maxRecDepth 30000

theorem save_safe_map (r : Rounding) (p : Plans) (c : Shape) (flag : Bool) : StepSafeMap r p (Program.save c flag) := by
  intro b s h
  cases flag
  · rw [Program.save,Safety.stepSafe_unfold]
    simp only [Safety.safeOp_unfold,evalOp_unfold,Bool.false_eq_true,if_false,and_self]
  · rw [Program.save,Safety.stepSafe_unfold] at h ⊢
    simp only [Safety.safeOp_unfold,evalOp_unfold,if_true,true_and] at h ⊢
    apply Safety.traceSafeList_cons_intro
    · exact store_safe_map r p c.D c.D "p_h" "b_h" [] b s ((Safety.traceSafeList_cons _ _ _ _ _).mp h).1
    · intro t _;exact Safety.traceSafeList_nil _ _ _
#axiomsClean save_safe_map
end
end VeriTile.Bench.Repairs.AttentionFwdTriton1TileChecked.RoundedFP
