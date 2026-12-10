import bench.tritonbench_g.fast_rms_layernorm.Proofs.RoundedForwardRun
import bench.tritonbench_g.fast_rms_layernorm.Proofs.LegacyFPEquiv
namespace VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false
theorem backward_run (r : Rounding) (plans : Plans) (h : Call) (s : State Ext) :
    exec (model r plans) (Kernels.backward h) s =
      exec (engine (model r plans)) (Kernels.backward h) s := by
  cases mode : h.gemma
  all_goals
    simp (config := {maxSteps:=500000}) [Kernels.backward,mode,FP.Structural.exec,
      Kernels._rms_layernorm_backwardKernel,ComputeKernel.surfaceBody,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,engine,Algebra.withDefaultPrecision,
      resolvePrecision,ComputeDType.eraseDType,numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,
      State.setReg,ofFloat,toFloat,FP.Structural.store,Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals try rfl
#axiomsClean backward_run
end
end VeriTile.Bench.Repairs.FastRmsLayernorm.RoundedFP
