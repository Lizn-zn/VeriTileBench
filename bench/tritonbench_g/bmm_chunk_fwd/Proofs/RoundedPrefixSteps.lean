import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedOps
namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd FPSuccess
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 36000
set_option linter.unusedSimpArgs false

theorem prefix_match (r : Rounding) (plans : Plans) (h : Host.Call) (c : Host.Config)
    (ha : h.aStorage=.fp32) (hb : h.bStorage=.fp32) (s : State Ext) :
    run (model r plans) (branch h c).before s=run (old r plans) (branch h c).before s := by
  cases hc : h.causal <;> cases hs : h.hasSeq
  all_goals simp (maxSteps := 400000) [parts,branch,Kernels.source,Host.Call.kernel,ha,hb,hc,hs,
    TypedSource.specialize,VeriTile.Bench.Repairs.BmmChunkFwd.Kernels.mainSource,
    VeriTile.Bench.Repairs.BmmChunkFwd._bmm_chunk_fwd_kernel_repairedKernel,Source.conditional?,Source.signedRange?,
    ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    Option.bind,engine,Algebra.withDefaultPrecision,resolvePrecision,Ops.algebra,ComputeDType.eraseDType,
    numeric,natLt,natLe,numericLt,numericLe,bop,ofFloat,toFloat,Region.cast,State.setReg,old,actualOps]
  all_goals try rfl

#axiomsClean prefix_match
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
