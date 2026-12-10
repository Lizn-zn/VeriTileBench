import bench.tritonbench_g.chunk_delta_fwd.Proofs.RoundedBodySteps
namespace VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt ChunkDeltaFwd
open VeriTile.Bench.Repairs.ChunkGlaFwd.FPOutput (DotPrimitive withDot)
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false

theorem outer_prefix_run (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    run (model r plans) (outer p).before s=run (old r plans) (outer p).before s := by
  simp [run,ChunkDeltaFwd.inner,ChunkDeltaFwd.outer,chunk_delta_rule_fwd_kernel_hKernel,ComputeKernel.surfaceBody,
    Source.countedLoop?,Option.map,Option.getD,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,numeric,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,actualDot,FP.ScalarReduction.algebra,algebraOf,
    Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals rfl

#axiomsClean outer_prefix_run

theorem inner_prefix_run (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    run (model r plans) (ChunkDeltaFwd.inner p).before s=run (old r plans) (ChunkDeltaFwd.inner p).before s := by
  simp [run,ChunkDeltaFwd.inner,ChunkDeltaFwd.outer,chunk_delta_rule_fwd_kernel_hKernel,ComputeKernel.surfaceBody,
    Source.countedLoop?,Option.map,Option.getD,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,numeric,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,actualDot,FP.ScalarReduction.algebra,algebraOf,
    Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals rfl

#axiomsClean inner_prefix_run

theorem inner_tail_run (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    run (model r plans) (ChunkDeltaFwd.inner p).after s=run (old r plans) (ChunkDeltaFwd.inner p).after s := by
  simp [run,ChunkDeltaFwd.inner,ChunkDeltaFwd.outer,chunk_delta_rule_fwd_kernel_hKernel,ComputeKernel.surfaceBody,
    Source.countedLoop?,Option.map,Option.getD,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,numeric,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,actualDot,FP.ScalarReduction.algebra,algebraOf,
    Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals rfl

#axiomsClean inner_tail_run

theorem outer_tail_run (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    run (model r plans) (outer p).after s=run (old r plans) (outer p).after s := by
  simp [run,ChunkDeltaFwd.inner,ChunkDeltaFwd.outer,chunk_delta_rule_fwd_kernel_hKernel,ComputeKernel.surfaceBody,
    Source.countedLoop?,Option.map,Option.getD,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,numeric,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,actualDot,FP.ScalarReduction.algebra,algebraOf,
    Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals rfl

#axiomsClean outer_tail_run

end
end VeriTile.Bench.Repairs.ChunkDeltaFwdStaticDot.RoundedFP
