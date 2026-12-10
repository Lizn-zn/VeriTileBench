import bench.tritonbench_g.attention_fwd_triton3.Proofs.RoundedOps
namespace VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.Repairs.AttentionFwdTriton3
open VeriTile.Bench.Repairs.ContextAttnMistral
open Host
noncomputable section
set_option maxHeartbeats 20000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false

theorem prefix_steps (r : Rounding) (plans : Plans) (c : Call) (s : State Ext)
    (i : Fin (Reference.parts c).before.length) :
    step (model r plans) (Reference.parts c).before[i] s=step (old r plans) (Reference.parts c).before[i] s := by
  change Fin 34 at i
  fin_cases i <;> simp (maxSteps := 300000) [Reference.parts,Kernels.source,Quoted.kernel,
    DSL.CallValue.natural,DSL.CallValue.integer,DSL.CallValue.fp32,
    _attn_fwdKernel,_attn_fwd_key_mask_cseKernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.fp32,
    ComputeKernel.surfaceBody,Source.intRange?,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    Option.bind,ComputeDType.eraseDType,State.setReg,engine,Algebra.withDefaultPrecision,
    FPBackend.Ops.algebra,resolvePrecision,numeric,numericLt,numericLe,numericEq,
    natLt,natLe,integralFloorDiv,integralMod,ofFloat,toFloat,Region.cast,boundaryZero,TileShape.axisDim,
    bop,Broadcast.leftIndex,Broadcast.rightIndex,model,actualOps,dotReal,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals try rfl
#axiomsClean prefix_steps
end
end VeriTile.Bench.Repairs.AttentionFwdTriton3ScalarCast.RoundedFP
