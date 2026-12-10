import bench.tritonbench_g.chunk_gla_simple.FPEquiv
import bench.tritonbench_g.chunk_gla_simple.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.BackendCongruence
namespace VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Host
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 32000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

def adapted (r : Rounding) (plans : Plans) : Algebra Ext :=
  {model r plans with cast := fun p src dst x => (model r plans).cast (if dst=.fp32 then none else p) src dst x}

theorem prefix_congr (r : Rounding) (plans : Plans) (c : Shape) (scale : ℝ) (s : State Ext) :
    run (model r plans) (Typed.parts c scale).before s = run (engine (adapted r plans)) (Typed.parts c scale).before s := by
  simp [Typed.parts,kernel,fp32Original,chunk_simple_gla_fwd_kernel_o_repairedKernel,ComputeKernel.surfaceBody,Source.intRange?,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,engine,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg,
    adapted,FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]

theorem body_congr (r : Rounding) (plans : Plans) (c : Shape) (scale : ℝ) (s : State Ext) :
    run (model r plans) (Typed.parts c scale).body s = run (engine (adapted r plans)) (Typed.parts c scale).body s := by
  simp [Typed.parts,kernel,fp32Original,chunk_simple_gla_fwd_kernel_o_repairedKernel,ComputeKernel.surfaceBody,Source.intRange?,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,engine,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg,
    adapted,FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]

theorem tail_congr (r : Rounding) (plans : Plans) (c : Shape) (scale : ℝ) (s : State Ext) :
    run (model r plans) (Typed.parts c scale).after s = run (engine (adapted r plans)) (Typed.parts c scale).after s := by
  simp [Typed.parts,kernel,fp32Original,chunk_simple_gla_fwd_kernel_o_repairedKernel,ComputeKernel.surfaceBody,Source.intRange?,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,engine,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg,
    adapted,FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType,FP.Structural.store,evalOffsets,evalDeltas]

theorem prefix_safe_congr (r : Rounding) (plans : Plans) (c : Shape) (scale : ℝ) (s : State Ext) (bounds : RegionName → Nat) :
    Safety.traceSafeList (model r plans) bounds (Typed.parts c scale).before s ↔
      Safety.traceSafeList (engine (adapted r plans)) bounds (Typed.parts c scale).before s := by
  simp (maxSteps := 1600000) [Typed.parts,kernel,fp32Original,chunk_simple_gla_fwd_kernel_o_repairedKernel,ComputeKernel.surfaceBody,Source.intRange?,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
    Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,evalOffsets,evalDeltas,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,engine,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,numeric,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg,
    adapted,FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType,FP.Structural.store]

#axiomsClean prefix_safe_congr

theorem body_safe_congr (r : Rounding) (plans : Plans) (c : Shape) (scale : ℝ) (s : State Ext) (bounds : RegionName → Nat) :
    Safety.traceSafeList (model r plans) bounds (Typed.parts c scale).body s ↔
      Safety.traceSafeList (engine (adapted r plans)) bounds (Typed.parts c scale).body s := by
  simp (maxSteps := 1600000) [Typed.parts,kernel,fp32Original,chunk_simple_gla_fwd_kernel_o_repairedKernel,ComputeKernel.surfaceBody,Source.intRange?,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
    Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,evalOffsets,evalDeltas,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,engine,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,numeric,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg,
    adapted,FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType,FP.Structural.store]

#axiomsClean body_safe_congr

theorem tail_safe_congr (r : Rounding) (plans : Plans) (c : Shape) (scale : ℝ) (s : State Ext) (bounds : RegionName → Nat) :
    Safety.traceSafeList (model r plans) bounds (Typed.parts c scale).after s ↔
      Safety.traceSafeList (engine (adapted r plans)) bounds (Typed.parts c scale).after s := by
  simp (maxSteps := 1600000) [Typed.parts,kernel,fp32Original,chunk_simple_gla_fwd_kernel_o_repairedKernel,ComputeKernel.surfaceBody,Source.intRange?,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
    Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,evalOffsets,evalDeltas,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,engine,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,numeric,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,TileShape.axisDim,Region.cast,State.setReg,
    adapted,FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType,FP.Structural.store]

#axiomsClean tail_safe_congr

#axiomsClean prefix_congr
#axiomsClean body_congr
#axiomsClean tail_congr
end
end VeriTile.Bench.Repairs.ChunkGlaSimpleMinDotTile.RoundedFP
