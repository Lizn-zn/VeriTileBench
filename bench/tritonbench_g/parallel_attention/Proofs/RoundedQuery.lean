import bench.tritonbench_g.parallel_attention.Proofs.RoundedDot
namespace VeriTile.Bench.Repairs.ParallelAttentionKernel.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.ParallelAttention IOData Fused
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false
theorem actual_query_local_run (r : Rounding) (plans : RoundedExt.Plans) (c : QueryConfig) (s : State Ext) :
    run (model r plans) (((Fused.loopBody (queryKernel c) 17).drop 6).take 2) s =
      run (model r plans) (((Fused.loopBody (Fused.query c) 17).drop 6).take 1) s := by
  simp [Fused.loopBody,queryKernel,query,querySource,fusedQuerySource,
    ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    Option.bind,ComputeDType.eraseDType,model,FP.ScalarReduction.algebra,algebraOf,dotSpec,format]
  cases hq : s.regs .real [c.BTL,c.BK] "b_q" <;>
    cases hk : s.regs .real [c.BTS,c.BK] "b_k" <;>
    cases hm : s.regs .bool [c.BTL,c.BTS] "m_s" <;>
    simp [hq,hk,hm,Option.bind,State.setReg]
  funext d sh n; split <;> simp_all

theorem actual_query_local_safe (r : Rounding) (plans : RoundedExt.Plans) (c : QueryConfig) (cap : RegionName → Nat) (s : State Ext) :
    Safety.traceSafeList (model r plans) cap (((Fused.loopBody (queryKernel c) 17).drop 6).take 2) s ↔
      Safety.traceSafeList (model r plans) cap (((Fused.loopBody (Fused.query c) 17).drop 6).take 1) s := by
  simp [Fused.loopBody,queryKernel,query,querySource,fusedQuerySource,
    ComputeKernel.surfaceBody,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
    Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,model,FP.ScalarReduction.algebra,algebraOf,dotSpec,format]
  cases hq : s.regs .real [c.BTL,c.BK] "b_q" <;>
    cases hk : s.regs .real [c.BTS,c.BK] "b_k" <;>
    cases hm : s.regs .bool [c.BTL,c.BTS] "m_s" <;>
    simp [hq,hk,hm,Option.bind,State.setReg]
theorem actual_query_body_equal (r : Rounding) (plans : RoundedExt.Plans) (c : QueryConfig) :
    CodeEq (model r plans) (Fused.loopBody (queryKernel c) 17) (Fused.loopBody (Fused.query c) 17) := by
  rw [Fused.split_code (Fused.loopBody (queryKernel c) 17) 6 2,
    Fused.split_code (Fused.loopBody (Fused.query c) 17) 6 1]
  apply CodeEq.append
  · apply CodeEq.append
    · have h : (Fused.loopBody (queryKernel c) 17).take 6=(Fused.loopBody (Fused.query c) 17).take 6 := rfl
      rw [h]; exact CodeEq.refl (model r plans) _
    · exact ⟨actual_query_local_run r plans c,actual_query_local_safe r plans c⟩
  · have h : (Fused.loopBody (queryKernel c) 17).drop 8=(Fused.loopBody (Fused.query c) 17).drop 7 := rfl
    change CodeEq (model r plans) ((Fused.loopBody (queryKernel c) 17).drop 8) ((Fused.loopBody (Fused.query c) 17).drop 7)
    rw [h]; exact CodeEq.refl (model r plans) _

theorem actual_query_equal (r : Rounding) (plans : RoundedExt.Plans) (c : QueryConfig) :
    CodeEq (model r plans) (queryKernel c).surfaceBody (Fused.query c).surfaceBody := by
  rw [Fused.split_code (queryKernel c).surfaceBody 17 1,Fused.split_code (Fused.query c).surfaceBody 17 1]
  apply CodeEq.append
  · apply CodeEq.append
    · have h : (queryKernel c).surfaceBody.take 17=(Fused.query c).surfaceBody.take 17 := rfl
      rw [h]; exact CodeEq.refl (model r plans) _
    · change CodeEq (model r plans) [.forRangeDyn "_" _ _ _ (Fused.loopBody (queryKernel c) 17)]
        [.forRangeDyn "_" _ _ _ (Fused.loopBody (Fused.query c) 17)]
      exact (dynamic_context (actual_query_body_equal r plans c) _ _ _ _).singleton
  · have h : (queryKernel c).surfaceBody.drop 18=(Fused.query c).surfaceBody.drop 18 := rfl
    change CodeEq (model r plans) ((queryKernel c).surfaceBody.drop 18) ((Fused.query c).surfaceBody.drop 18)
    rw [h]; exact CodeEq.refl (model r plans) _

theorem actual_query_run (r : Rounding) (plans : RoundedExt.Plans) (c : QueryConfig) (s : State Ext) :
    FP.Structural.exec (model r plans) (queryKernel c) s=FP.Structural.exec (model r plans) (Fused.query c) s := by
  cases h : queryKernel c; cases hc : Fused.query c
  simpa only [h,hc,ComputeKernel.surfaceBody,FP.Structural.exec] using (actual_query_equal r plans c).run s

theorem actual_query_safe (r : Rounding) (plans : RoundedExt.Plans) (c : QueryConfig) (cap : RegionName → Nat) (s : State Ext) :
    TraceSafe (model r plans) cap (queryKernel c) s ↔ TraceSafe (model r plans) cap (Fused.query c) s := (actual_query_equal r plans c).safe cap s

#axiomsClean actual_query_run
#axiomsClean actual_query_safe
end
end VeriTile.Bench.Repairs.ParallelAttentionKernel.RoundedFP
