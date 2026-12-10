import bench.tritonbench_g.attention_kernel.Proofs.RoundedBodySteps
namespace VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole001 Source
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false
theorem original_safe_steps (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext)
    (bounds : RegionName→Nat) (i : Fin (Source.parts p).body.length) :
    Safety.stepSafe (model r plans) bounds ((Source.parts p).body[i]) s ↔ Safety.stepSafe (engine (withDot (adapted r plans) (actualDot r plans))) bounds ((Source.parts p).body[i]) s := by
  rcases p with ⟨storage,Q,K,V,Bias,Out,q,k,v,bias,o,batches,heads,length,dim,bm,bn,scale⟩
  cases storage <;> change Fin 16 at i
  all_goals fin_cases i <;> simp (maxSteps := 300000) [Source.parts,Source.partsAs,Source.kernel,Source.kernelAs,TypedSource.repaired,TypedSource.FP16.repaired,TypedSource.BF16.repaired,TypedSource._fwd_kernel_alignedKernel,TypedSource.Storage.float,TypedSource.Storage.tile,
    ComputeKernel.surfaceBody,Triton.Source.dynamicRange?,Triton.Source.prefixBefore,Option.map,Option.getD,
    Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
    Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,adapted,actualDot,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals try rfl

#axiomsClean original_safe_steps
end
end VeriTile.Bench.Repairs.AttentionKernel.RoundedFP
