import bench.tritonbench_g.quantize_kv_transform.Proofs.RoundedConnection

namespace VeriTile.Bench.Repairs.QuantizeKvTransform.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem source_none (x : Ports) (p : Parameters) (s : State Ext) (hw : 0<p.width)
    (defined : ¬ Defined x p s) :
    exec x.model (_fwd_kernel_destindex_copy_quantize_kvKernel p) s= none := by
  have hcollect : collectValues? (fun i=>x.cv (quotient x p s i))=none := by
    unfold collectValues? Defined at *
    rw [dif_neg defined]
  have hzero : (0.0:ℝ)=0 := by norm_num
  have hone : (1.0:ℝ)=1 := by norm_num
  have hlevels : (127.0:ℝ)=127 := by norm_num
  simp [_fwd_kernel_destindex_copy_quantize_kvKernel,FP.Structural.exec,ComputeKernel.surfaceBody,
    FP.Structural.run,FP.Structural.step,FP.Structural.evalExpr,FP.Structural.evalComputeOp,
    FP.Structural.evalOp_unfold,FP.Structural.store,
    FP.Structural.numeric,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,FP.Structural.bop,
    Ports.adapted,KernelExecution.backend,ComputeDType.eraseDType,ofFloat,toFloat,Region.cast,Option.bind,
    TileShape.axisDim,KernelResult.index_toNat,KernelResult.index2_toNat,Broadcast.leftIndex,Broadcast.rightIndex,hw,x.eq_support,x.cv_support,hzero,hone,hlevels]
  -- Rewrite the only partial primitive using the explicit numeric domain.
  simp [quotient,KernelResult.loaded,KernelResult.denominator,KernelResult.scale,KernelResult.maximum,
    KernelResult.inputOffset,KernelResult.active,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex] at hcollect
  rw [hcollect]
  try rfl

theorem candidate_none (x : Ports) (p : Parameters) (s : State Ext) (hw : 0<p.width)
    (defined : ¬ Defined x p s) :
    exec x.model (_fwd_kernel_destindex_copy_quantize_kv_candidateKernel p) s= none := by
  have hcollect : collectValues? (fun i=>x.cv (quotient x p s i))=none := by
    unfold collectValues? Defined at *
    rw [dif_neg defined]
  have hzero : (0.0:ℝ)=0 := by norm_num
  have hone : (1.0:ℝ)=1 := by norm_num
  have hlevels : (127.0:ℝ)=127 := by norm_num
  simp [_fwd_kernel_destindex_copy_quantize_kv_candidateKernel,FP.Structural.exec,ComputeKernel.surfaceBody,
    FP.Structural.run,FP.Structural.step,FP.Structural.evalExpr,FP.Structural.evalComputeOp,
    FP.Structural.evalOp_unfold,FP.Structural.store,
    FP.Structural.numeric,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,FP.Structural.bop,
    Ports.adapted,KernelExecution.backend,ComputeDType.eraseDType,ofFloat,toFloat,Region.cast,Option.bind,
    TileShape.axisDim,KernelResult.index_toNat,KernelResult.index2_toNat,Broadcast.leftIndex,Broadcast.rightIndex,hw,x.eq_support,x.cv_support,hzero,hone,hlevels]
  -- Rewrite the only partial primitive using the explicit numeric domain.
  simp [quotient,KernelResult.loaded,KernelResult.denominator,KernelResult.scale,KernelResult.maximum,
    KernelResult.inputOffset,KernelResult.active,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex] at hcollect
  rw [hcollect]
  try rfl

#axiomsClean source_none
#axiomsClean candidate_none
end
end VeriTile.Bench.Repairs.QuantizeKvTransform.RoundedFP
