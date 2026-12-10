import bench.tritonbench_g.bmm_optimized.Proofs.RoundedNumerics

namespace VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt BmmOptimized Source Execution
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private theorem prelude_bridge (r : Rounding) (plans : Plans) (cfg : Parameters) (s : State Ext) :
    Execution.run zeroScalar (model r plans) (Source.prelude cfg) s =
      FP.Structural.run (model r plans) (Source.prelude cfg) s := by
  cases dm : cfg.divM <;> cases dn : cfg.divN <;> cases dk : cfg.divK
  all_goals
    simp only [Source.prelude,Source.parts,Source.kernel,Source.bmm_kernel,Source.bmm_kernel_quotient_remainderKernel,
      Bool.false_eq_true,Bool.true_eq,VeriTile.Triton.Source.dynamicRange?,ComputeKernel.surfaceBody,
      dm,dn,dk,Option.map,Option.getD,beq_self_eq_true,↓reduceIte,
      Execution.run,Execution.step,Execution.localStep,FP.Structural.run,FP.Structural.step]
    simp [Execution.algebra,evalExpr,evalComputeOp,evalOp_unfold,zeroScalar,
      numeric,FP.Structural.bop,natLt,numericLt,numericEq,ComputeDType.eraseDType,Region.cast,
      Option.bind,integralFloorDiv,integralMod,Broadcast.leftIndex,Broadcast.rightIndex]

theorem prelude_execution (r : Rounding) (plans : Plans) (cfg : Parameters) (s : State Ext) :
    FP.Structural.run (model r plans) (Source.prelude cfg) s=some (preludeResult zeroScalar cfg s) := by
  rw [←prelude_bridge]
  exact Execution.preludeExecution zeroScalar (model r plans) cfg s

#axiomsClean prelude_execution
end
end VeriTile.Bench.Repairs.BmmOptimizedGridAxesChecked.RoundedFP
