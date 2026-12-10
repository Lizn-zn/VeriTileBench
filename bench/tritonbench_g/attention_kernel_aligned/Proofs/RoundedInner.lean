import bench.tritonbench_g.attention_kernel_aligned.Proofs.RoundedPrimitives
namespace VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Full Whole FPValue
noncomputable section
set_option maxHeartbeats 15000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
set_option linter.unusedTactic false
set_option linter.unreachableTactic false
theorem inner_agrees (r : Rounding) (plans : Plans) (bf16 : Bool) (p : Parameters) :
    BackendCongruent (model r plans) (old r plans) (inner bf16 p) := by
  apply list_backend_congruence_of_steps
  all_goals intro i s
  all_goals try intro b
  all_goals cases bf16 <;> change Fin 16 at i <;> fin_cases i
  all_goals
    first | rfl |
      simp [prefixCode,inner,suffix,Source.prologue,BF16.Source.prologue,Source.body,BF16.Source.body,Source.epilogue,BF16.Source.epilogue,
        Source.source,BF16.Source.source,Source.typedSurface,BF16.Source.typedSurface,
        Pasted._fwd_kernel_aligned_fp16Kernel,Pasted._fwd_kernel_aligned_bf16Kernel,ComputeKernel.surfaceBody,
        step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,bop,numeric,ofFloat,toFloat,ComputeDType.eraseDType,
        Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,
        Safety.safeAddress_unfold,Safety.addressSafe_unfold,Safety.safeMask_unfold,Safety.maskActive_unfold]
  all_goals try rfl
#axiomsClean inner_agrees
end
end VeriTile.Bench.Repairs.AttentionKernelAligned.RoundedFP
