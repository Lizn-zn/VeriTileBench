import bench.tritonbench_g.attention_forward_triton.Proofs.RoundedBodySteps
namespace VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Source
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false
theorem hoisted_prefix (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    run (model r plans) (HoistedSource.parts p).before s = run (engine (withDot (adapted r plans) (actualDot r plans))) (HoistedSource.parts p).before s := by
  simp (maxSteps := 1000000) [HoistedSource.parts,HoistedSource.kernel,TypedSource.hoistedHeadMask,_attn_fwd_head_maskKernel,
    ComputeKernel.surfaceBody,HoistedSource.counter,Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,adapted,actualDot,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]

#axiomsClean hoisted_prefix

theorem hoisted_prefix_safe (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (bounds : RegionName→Nat) :
    Safety.traceSafeList (model r plans) bounds (HoistedSource.parts p).before s ↔ Safety.traceSafeList (engine (withDot (adapted r plans) (actualDot r plans))) bounds (HoistedSource.parts p).before s := by
  simp (maxSteps := 2000000) [HoistedSource.parts,HoistedSource.kernel,TypedSource.hoistedHeadMask,_attn_fwd_head_maskKernel,
    ComputeKernel.surfaceBody,HoistedSource.counter,Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
    Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,adapted,actualDot,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]

#axiomsClean hoisted_prefix_safe

theorem hoisted_tail (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    run (model r plans) (HoistedSource.parts p).after s = run (engine (withDot (adapted r plans) (actualDot r plans))) (HoistedSource.parts p).after s := by
  simp (maxSteps := 1000000) [HoistedSource.parts,HoistedSource.kernel,TypedSource.hoistedHeadMask,_attn_fwd_head_maskKernel,
    ComputeKernel.surfaceBody,HoistedSource.counter,Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,adapted,actualDot,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]

#axiomsClean hoisted_tail

theorem hoisted_tail_safe (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) (bounds : RegionName→Nat) :
    Safety.traceSafeList (model r plans) bounds (HoistedSource.parts p).after s ↔ Safety.traceSafeList (engine (withDot (adapted r plans) (actualDot r plans))) bounds (HoistedSource.parts p).after s := by
  simp (maxSteps := 2000000) [HoistedSource.parts,HoistedSource.kernel,TypedSource.hoistedHeadMask,_attn_fwd_head_maskKernel,
    ComputeKernel.surfaceBody,HoistedSource.counter,Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,
    Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
    Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,adapted,actualDot,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]

#axiomsClean hoisted_tail_safe

end
end VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
