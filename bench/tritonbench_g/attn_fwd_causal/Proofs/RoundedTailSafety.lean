import bench.tritonbench_g.attn_fwd_causal.Proofs.RoundedBodySteps
namespace VeriTile.Bench.Repairs.AttnFwdCausal.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Source
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false

theorem tail_safe_step (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (bounds : RegionName→Nat) (i : Fin (Source.diagonal p).after.length) :
    Safety.stepSafe (model r plans) bounds (Source.diagonal p).after[i] s ↔
      Safety.stepSafe (old r plans) bounds (Source.diagonal p).after[i] s := by
  change Fin 8 at i
  fin_cases i <;> simp (maxSteps := 300000) [Source.middle,Source.loopParts,Source.diagonal,Source.parts,Source.kernel,TypedSource._attn_fwdKernel,
    ComputeKernel.surfaceBody,Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,
    Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
    Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,adapted,actualDot,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals try rfl

#axiomsClean tail_safe_step
end
end VeriTile.Bench.Repairs.AttnFwdCausal.RoundedFP
