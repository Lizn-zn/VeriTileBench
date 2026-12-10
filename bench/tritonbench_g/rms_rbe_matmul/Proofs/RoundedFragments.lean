import bench.tritonbench_g.rms_rbe_matmul.Proofs.RoundedBackend

namespace VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open VeriTile.Bench.Repairs.RmsRbeMatmul
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem prefix_safe (r : Rounding) (plans : Plans) (fp8 : Bool)
    (p : KernelSource.Parameters) (s : State Ext) (bounds : RegionName→Nat) :
    Safety.traceSafeList (model r plans) bounds (KernelSource.prelude fp8 p) s ↔
      Safety.traceSafeList (KernelSource.engine (actualOps r plans)) bounds (KernelSource.prelude fp8 p) s := by
  cases fp8 <;> simp (maxSteps := 1600000) [Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
    Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,evalOffsets,evalDeltas,KernelSource.prelude,KernelSource.kernel,TypedSource.kernel,TypedSource.rms_matmul_rbeKernel,
    KernelSource.arguments,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
    FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp_unfold,FP.Structural.numeric,
    FP.Structural.bop,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,
    integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,Option.bind,ComputeDType.eraseDType,
    KernelSource.engine,Algebra.withDefaultPrecision,resolvePrecision,actualOps,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FP.Structural.store,State.setReg]
  all_goals try rfl


#axiomsClean prefix_safe

theorem loop_run (r : Rounding) (plans : Plans) (fp8 : Bool)
    (p : KernelSource.Parameters) (s : State Ext) :
    run (model r plans) (KernelSource.loop fp8 p) s =
      run (KernelSource.engine (actualOps r plans)) (KernelSource.loop fp8 p) s := by
  cases fp8 <;> simp [KernelSource.loop,KernelSource.kernel,TypedSource.kernel,TypedSource.rms_matmul_rbeKernel,
    KernelSource.arguments,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
    FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp_unfold,FP.Structural.numeric,
    FP.Structural.bop,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,
    integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,Option.bind,ComputeDType.eraseDType,
    KernelSource.engine,Algebra.withDefaultPrecision,resolvePrecision,actualOps,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FP.Structural.store,State.setReg]
  all_goals try rfl


#axiomsClean loop_run

theorem loop_safe (r : Rounding) (plans : Plans) (fp8 : Bool)
    (p : KernelSource.Parameters) (s : State Ext) (bounds : RegionName→Nat) :
    Safety.traceSafeList (model r plans) bounds (KernelSource.loop fp8 p) s ↔
      Safety.traceSafeList (KernelSource.engine (actualOps r plans)) bounds (KernelSource.loop fp8 p) s := by
  cases fp8 <;> simp (maxSteps := 1600000) [Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
    Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,evalOffsets,evalDeltas,KernelSource.loop,KernelSource.kernel,TypedSource.kernel,TypedSource.rms_matmul_rbeKernel,
    KernelSource.arguments,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
    FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp_unfold,FP.Structural.numeric,
    FP.Structural.bop,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,
    integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,Option.bind,ComputeDType.eraseDType,
    KernelSource.engine,Algebra.withDefaultPrecision,resolvePrecision,actualOps,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FP.Structural.store,State.setReg]
  all_goals try rfl


#axiomsClean loop_safe

theorem statistics_run (r : Rounding) (plans : Plans) (fp8 : Bool)
    (p : KernelSource.Parameters) (s : State Ext) :
    run (model r plans) (KernelSource.statistics fp8 p) s =
      run (KernelSource.engine (actualOps r plans)) (KernelSource.statistics fp8 p) s := by
  cases fp8 <;> simp [KernelSource.statistics,KernelSource.kernel,TypedSource.kernel,TypedSource.rms_matmul_rbeKernel,
    KernelSource.arguments,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
    FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp_unfold,FP.Structural.numeric,
    FP.Structural.bop,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,
    integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,Option.bind,ComputeDType.eraseDType,
    KernelSource.engine,Algebra.withDefaultPrecision,resolvePrecision,actualOps,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FP.Structural.store,State.setReg]
  all_goals try rfl


#axiomsClean statistics_run

theorem statistics_safe (r : Rounding) (plans : Plans) (fp8 : Bool)
    (p : KernelSource.Parameters) (s : State Ext) (bounds : RegionName→Nat) :
    Safety.traceSafeList (model r plans) bounds (KernelSource.statistics fp8 p) s ↔
      Safety.traceSafeList (KernelSource.engine (actualOps r plans)) bounds (KernelSource.statistics fp8 p) s := by
  cases fp8 <;> simp (maxSteps := 1600000) [Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
    Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,evalOffsets,evalDeltas,KernelSource.statistics,KernelSource.kernel,TypedSource.kernel,TypedSource.rms_matmul_rbeKernel,
    KernelSource.arguments,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
    FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp_unfold,FP.Structural.numeric,
    FP.Structural.bop,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,
    integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,Option.bind,ComputeDType.eraseDType,
    KernelSource.engine,Algebra.withDefaultPrecision,resolvePrecision,actualOps,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FP.Structural.store,State.setReg]
  all_goals try rfl


#axiomsClean statistics_safe

theorem rotation_run (r : Rounding) (plans : Plans) (fp8 : Bool)
    (p : KernelSource.Parameters) (s : State Ext) :
    run (model r plans) (KernelSource.rotation fp8 p) s =
      run (KernelSource.engine (actualOps r plans)) (KernelSource.rotation fp8 p) s := by
  cases fp8 <;> simp [KernelSource.rotation,KernelSource.kernel,TypedSource.kernel,TypedSource.rms_matmul_rbeKernel,
    KernelSource.arguments,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
    FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp_unfold,FP.Structural.numeric,
    FP.Structural.bop,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,
    integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,Option.bind,ComputeDType.eraseDType,
    KernelSource.engine,Algebra.withDefaultPrecision,resolvePrecision,actualOps,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FP.Structural.store,State.setReg]
  all_goals try rfl


#axiomsClean rotation_run

theorem rotation_safe (r : Rounding) (plans : Plans) (fp8 : Bool)
    (p : KernelSource.Parameters) (s : State Ext) (bounds : RegionName→Nat) :
    Safety.traceSafeList (model r plans) bounds (KernelSource.rotation fp8 p) s ↔
      Safety.traceSafeList (KernelSource.engine (actualOps r plans)) bounds (KernelSource.rotation fp8 p) s := by
  cases fp8 <;> simp (maxSteps := 1600000) [Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
    Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,evalOffsets,evalDeltas,KernelSource.rotation,KernelSource.kernel,TypedSource.kernel,TypedSource.rms_matmul_rbeKernel,
    KernelSource.arguments,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
    FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp_unfold,FP.Structural.numeric,
    FP.Structural.bop,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,
    integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,Option.bind,ComputeDType.eraseDType,
    KernelSource.engine,Algebra.withDefaultPrecision,resolvePrecision,actualOps,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FP.Structural.store,State.setReg]
  all_goals try rfl


#axiomsClean rotation_safe

theorem stores_run (r : Rounding) (plans : Plans) (fp8 : Bool)
    (p : KernelSource.Parameters) (s : State Ext) :
    run (model r plans) (KernelSource.stores fp8 p) s =
      run (KernelSource.engine (actualOps r plans)) (KernelSource.stores fp8 p) s := by
  cases fp8 <;> simp [KernelSource.stores,KernelSource.kernel,TypedSource.kernel,TypedSource.rms_matmul_rbeKernel,
    KernelSource.arguments,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
    FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp_unfold,FP.Structural.numeric,
    FP.Structural.bop,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,
    integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,Option.bind,ComputeDType.eraseDType,
    KernelSource.engine,Algebra.withDefaultPrecision,resolvePrecision,actualOps,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FP.Structural.store,State.setReg]
  all_goals try rfl


#axiomsClean stores_run

theorem stores_safe (r : Rounding) (plans : Plans) (fp8 : Bool)
    (p : KernelSource.Parameters) (s : State Ext) (bounds : RegionName→Nat) :
    Safety.traceSafeList (model r plans) bounds (KernelSource.stores fp8 p) s ↔
      Safety.traceSafeList (KernelSource.engine (actualOps r plans)) bounds (KernelSource.stores fp8 p) s := by
  cases fp8 <;> simp (maxSteps := 1600000) [Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
    Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
    Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,evalOffsets,evalDeltas,KernelSource.stores,KernelSource.kernel,TypedSource.kernel,TypedSource.rms_matmul_rbeKernel,
    KernelSource.arguments,ComputeKernel.surfaceBody,FP.Structural.run,FP.Structural.step,
    FP.Structural.evalExpr,FP.Structural.evalComputeOp,FP.Structural.evalOp_unfold,FP.Structural.numeric,
    FP.Structural.bop,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,
    integralFloorDiv,integralMod,Region.cast,ofFloat,toFloat,Option.bind,ComputeDType.eraseDType,
    KernelSource.engine,Algebra.withDefaultPrecision,resolvePrecision,actualOps,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FP.Structural.store,State.setReg]
  all_goals try rfl


#axiomsClean stores_safe

end
end VeriTile.Bench.Repairs.RmsRbeMatmulLaunchGuard.RoundedFP
