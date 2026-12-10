import bench.tritonbench_g.attention_forward_triton.Proofs.RoundedBodySteps
namespace VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Source
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false
theorem hoisted_safe_steps (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (bounds : RegionName→Nat) (i : Fin (HoistedSource.parts p).body.length) :
    Safety.stepSafe (model r plans) bounds ((HoistedSource.parts p).body[i]) s ↔ Safety.stepSafe (engine (withDot (adapted r plans) (actualDot r plans))) bounds ((HoistedSource.parts p).body[i]) s := by
  change Fin 21 at i
  fin_cases i <;> simp (maxSteps := 300000) [HoistedSource.parts,HoistedSource.kernel,TypedSource.hoistedHeadMask,_attn_fwd_head_maskKernel,
    ComputeKernel.surfaceBody,HoistedSource.counter,Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,
    Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
    Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,adapted,actualDot,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals try rfl

#axiomsClean hoisted_safe_steps
end
end VeriTile.Bench.Repairs.AttentionForwardTriton.RoundedFP
