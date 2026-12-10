import bench.tritonbench_g.quantize_kv_transform.FPEquiv
import bench.tritonbench_g.quantize_kv_transform.Proofs.LegacyFPEquiv

namespace VeriTile.Bench.Repairs.QuantizeKvTransform.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelSource
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

structure Ports where
  model : Algebra Ext
  equal : Ext→Ext→Bool
  cv : Ext→Option Int
  eq_support : model.compareEq (some .fp32) .real=some equal
  cv_support : model.floatToInt (some .fp32) .real 8=some cv

def Ports.convert (x : Ports) (v : Ext) : Int := (x.cv v).getD 0
def Ports.adapted (x : Ports) : Algebra Ext := KernelExecution.backend x.model x.convert x.equal

def quotient (x : Ports) (p : Parameters) (s : State Ext) (i : TileIndex [p.height,p.width]) :=
  x.model.binary (some .fp32) .real .div (KernelResult.loaded x.model p s i)
    (KernelResult.denominator x.model x.equal p s i.1)

def Defined (x : Ports) (p : Parameters) (s : State Ext) : Prop :=
  ∀ i,(x.cv (quotient x p s i)).isSome

private theorem collect_defined {ι : Type} (x : Ports) (f : ι→Ext)
    (h : ∀ i,(x.cv (f i)).isSome) :
    collectValues? (fun i=>x.cv (f i))=some (fun i=>x.convert (f i)) := by
  unfold collectValues?
  rw [dif_pos h]
  congr 1
  funext i
  unfold Ports.convert
  exact Option.get_eq_getD _

theorem source_run (x : Ports) (p : Parameters) (s : State Ext) (hw : 0<p.width)
    (defined : Defined x p s) :
    exec x.model (_fwd_kernel_destindex_copy_quantize_kvKernel p) s=
      exec x.adapted (_fwd_kernel_destindex_copy_quantize_kvKernel p) s := by
  have hcollect := collect_defined x (quotient x p s) defined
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
  simp [Ports.convert,Option.bind,collectValues?_some,FP.Structural.bop,
    Broadcast.leftIndex,Broadcast.rightIndex,State.masked_scatter_regs]
  try rfl

theorem candidate_run (x : Ports) (p : Parameters) (s : State Ext) (hw : 0<p.width)
    (defined : Defined x p s) :
    exec x.model (_fwd_kernel_destindex_copy_quantize_kv_candidateKernel p) s=
      exec x.adapted (_fwd_kernel_destindex_copy_quantize_kv_candidateKernel p) s := by
  have hcollect := collect_defined x (quotient x p s) defined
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
  simp [Ports.convert,Option.bind,collectValues?_some,FP.Structural.bop,
    Broadcast.leftIndex,Broadcast.rightIndex,State.masked_scatter_regs]
  try rfl

theorem source_safe (x : Ports) (p : Parameters) (s : State Ext) (hw : 0<p.width)
    (defined : Defined x p s) (bounds : RegionName → Nat) :
    TraceSafe x.model bounds (_fwd_kernel_destindex_copy_quantize_kvKernel p) s ↔
      TraceSafe x.adapted bounds (_fwd_kernel_destindex_copy_quantize_kvKernel p) s := by
  have hcollect := collect_defined x (quotient x p s) defined
  have hzero : (0.0:ℝ)=0 := by norm_num
  have hone : (1.0:ℝ)=1 := by norm_num
  have hlevels : (127.0:ℝ)=127 := by norm_num
  simp (maxSteps := 1600000) [FP.Structural.TraceSafe, Safety.traceSafeList_unfold, Safety.stepSafe_unfold,
    Safety.safeExpr_unfold, Safety.safeCompute_unfold, Safety.safeOp_unfold, Safety.safeAddress_unfold,
    Safety.safeMask_unfold, Safety.addressSafe_unfold,Safety.maskActive_unfold,evalOffsets,evalDeltas, _fwd_kernel_destindex_copy_quantize_kvKernel,FP.Structural.exec,ComputeKernel.surfaceBody,
    FP.Structural.run,FP.Structural.step,FP.Structural.evalExpr,FP.Structural.evalComputeOp,
    FP.Structural.evalOp_unfold,FP.Structural.store,
    FP.Structural.numeric,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,FP.Structural.bop,
    Ports.adapted,KernelExecution.backend,ComputeDType.eraseDType,ofFloat,toFloat,Region.cast,Option.bind,
    TileShape.axisDim,KernelResult.index_toNat,KernelResult.index2_toNat,Broadcast.leftIndex,Broadcast.rightIndex,hw,x.eq_support,x.cv_support,hzero,hone,hlevels]
  -- Rewrite the only partial primitive using the explicit numeric domain.
  simp [quotient,KernelResult.loaded,KernelResult.denominator,KernelResult.scale,KernelResult.maximum,
    KernelResult.inputOffset,KernelResult.active,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex] at hcollect
  rw [hcollect]
  simp [Ports.convert,Option.bind,collectValues?_some,FP.Structural.bop,
    Broadcast.leftIndex,Broadcast.rightIndex,State.masked_scatter_regs]
  try rfl

theorem candidate_safe (x : Ports) (p : Parameters) (s : State Ext) (hw : 0<p.width)
    (defined : Defined x p s) (bounds : RegionName → Nat) :
    TraceSafe x.model bounds (_fwd_kernel_destindex_copy_quantize_kv_candidateKernel p) s ↔
      TraceSafe x.adapted bounds (_fwd_kernel_destindex_copy_quantize_kv_candidateKernel p) s := by
  have hcollect := collect_defined x (quotient x p s) defined
  have hzero : (0.0:ℝ)=0 := by norm_num
  have hone : (1.0:ℝ)=1 := by norm_num
  have hlevels : (127.0:ℝ)=127 := by norm_num
  simp (maxSteps := 1600000) [FP.Structural.TraceSafe, Safety.traceSafeList_unfold, Safety.stepSafe_unfold,
    Safety.safeExpr_unfold, Safety.safeCompute_unfold, Safety.safeOp_unfold, Safety.safeAddress_unfold,
    Safety.safeMask_unfold, Safety.addressSafe_unfold,Safety.maskActive_unfold,evalOffsets,evalDeltas, _fwd_kernel_destindex_copy_quantize_kv_candidateKernel,FP.Structural.exec,ComputeKernel.surfaceBody,
    FP.Structural.run,FP.Structural.step,FP.Structural.evalExpr,FP.Structural.evalComputeOp,
    FP.Structural.evalOp_unfold,FP.Structural.store,
    FP.Structural.numeric,FP.Structural.numericLt,FP.Structural.numericEq,FP.Structural.natLt,FP.Structural.bop,
    Ports.adapted,KernelExecution.backend,ComputeDType.eraseDType,ofFloat,toFloat,Region.cast,Option.bind,
    TileShape.axisDim,KernelResult.index_toNat,KernelResult.index2_toNat,Broadcast.leftIndex,Broadcast.rightIndex,hw,x.eq_support,x.cv_support,hzero,hone,hlevels]
  -- Rewrite the only partial primitive using the explicit numeric domain.
  simp [quotient,KernelResult.loaded,KernelResult.denominator,KernelResult.scale,KernelResult.maximum,
    KernelResult.inputOffset,KernelResult.active,FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex] at hcollect
  rw [hcollect]
  simp [Ports.convert,Option.bind,collectValues?_some,FP.Structural.bop,
    Broadcast.leftIndex,Broadcast.rightIndex,State.masked_scatter_regs]
  try rfl

#axiomsClean source_run
#axiomsClean candidate_run
#axiomsClean source_safe
#axiomsClean candidate_safe
end
end VeriTile.Bench.Repairs.QuantizeKvTransform.RoundedFP
