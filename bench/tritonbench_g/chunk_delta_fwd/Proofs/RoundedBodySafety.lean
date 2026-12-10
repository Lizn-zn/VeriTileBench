import bench.tritonbench_g.chunk_delta_fwd.Proofs.RoundedBodySteps
namespace VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt ChunkDeltaFwd
open VeriTile.Bench.Repairs.ChunkGlaFwd.FPOutput (DotPrimitive withDot)
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false

theorem body_safe_step (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (bounds : RegionName→Nat) (i : Fin (ChunkDeltaFwd.inner p).body.length) :
    Safety.stepSafe (model r plans) bounds (ChunkDeltaFwd.inner p).body[i] s ↔ Safety.stepSafe (old r plans) bounds (ChunkDeltaFwd.inner p).body[i] s := by
  change Fin 10 at i
  fin_cases i <;> simp [Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,run,ChunkDeltaFwd.inner,ChunkDeltaFwd.outer,chunk_delta_rule_fwd_kernel_hKernel,ComputeKernel.surfaceBody,
    Source.countedLoop?,Option.map,Option.getD,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,numeric,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,actualDot,FP.ScalarReduction.algebra,algebraOf,
    Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals rfl

#axiomsClean body_safe_step
end
end VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
