import bench.tritonbench_g.chunk_bwd_dqkg.Proofs.RoundedBodySteps
namespace VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt Whole Typed
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false

theorem prefix_step (r : Rounding) (plans : Plans) (p : Config) (s : State Ext)
    (i : Fin (Typed.parts p).before.length) :
    step (model r plans) (Typed.parts p).before[i] s =
      step (old r plans) (Typed.parts p).before[i] s := by
  change Fin 12 at i
  fin_cases i <;> simp (maxSteps := 300000) [Typed.parts,Whole.kernel,TypedSource.original,TypedSource.chunk_simple_gla_bwd_kernel_dqkgKernel,TypedSource.Storage.dtype,
    ComputeKernel.surfaceBody,Triton.Source.countedLoop?,Triton.Source.prefixBefore,Option.map,Option.getD,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,evalDeltas,boundaryZero,Option.bind,engine,withDot,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,integralFloorDiv,integralMod,natLe,numericLe,numericLt,natLt,bop,ofFloat,toFloat,
    TileShape.axisDim,Region.cast,State.setReg,FP.Structural.store,adapted,actualDot,
    FP.ScalarReduction.algebra,algebraOf,Rounding.round_none_zero,Rounding.apply,show (0.0:ℝ)=0 by norm_num,dotSpec,format,FloatDType.toTileDType,FloatDType.numericDType]
  all_goals try rfl

#axiomsClean prefix_step
end
end VeriTile.Bench.Repairs.ChunkBwdDqkg.RoundedFP
