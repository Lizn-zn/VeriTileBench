import bench.tritonbench_g.int_scaled_matmul.Proofs.RoundedUnscaledDot
import bench.tritonbench_g.int_scaled_matmul.Proofs.RoundedUnscaledCandidate
import bench.support.FP.KernelReplay

/-! Execution on the actual backend of the source prelude and both epilogues, retaining the old reached-state invariant and exact writeback. -/
namespace VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision001 BlockWord Safety
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
theorem prelude_actual (M : Algebra Ext) (p : Parameters) (s : State Ext) :
    run M (prelude p) s=some (preludeExecution M p s).val := by
  simp [preludeExecution,prelude, original, int_scaled_matmul_matmul_surface, VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaled,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaledSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.scaled,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.scaledSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.matmul_kernel_with_block_pointersKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.matmul_kernel_with_block_pointers_copy_freeKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.scaled_matmul_kernel_with_block_pointersKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.scaled_matmul_kernel_with_block_pointers_shared_indicesKernel,
    ComputeKernel.surfaceBody,
    run, step, evalExpr, evalComputeOp, evalOp_unfold, eval_intToSigned, evalOffsets, store, numeric,
    bop, natLt, numericEq, ComputeDType.eraseDType, ofFloat, toFloat,
    FloatDType.numericDType, FloatDType.toTileDType,
    Region.cast, Option.bind, integralFloorDiv, integralMod]
  try rfl
theorem epilogue_actual (M : Algebra Ext) (p : Parameters) (initial current : State Ext)
    (h : Invariant p initial (steps p) current) :
    run M (epilogue p) current=some (epilogueExecution M p initial current h).val := by
  simp [epilogueExecution,epilogue, original, int_scaled_matmul_matmul_surface, VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaled,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaledSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.scaled,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.scaledSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.matmul_kernel_with_block_pointersKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.matmul_kernel_with_block_pointers_copy_freeKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.scaled_matmul_kernel_with_block_pointersKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.scaled_matmul_kernel_with_block_pointers_shared_indicesKernel,
    ComputeKernel.surfaceBody,
    run, step, evalExpr, evalComputeOp, evalOp_unfold, evalOffsets, store, numeric,
    FP.Structural.bop, natLt, numericEq, ComputeDType.eraseDType, ofFloat, toFloat,
    FloatDType.numericDType, FloatDType.toTileDType,
    Region.cast, Option.bind, integralFloorDiv, integralMod,
    h.pidm, h.pidn, h.acc, h.memory, backend]
  try rfl
theorem candidate_epilogue_actual (M : Algebra Ext) (p : Parameters) (initial current : State Ext)
    (h : Invariant p initial (steps p) current) :
    run M (CopyFree.epilogue p) current=some (CopyFree.finish M p initial current h).val := by
  simp [CopyFree.finish,CopyFree.epilogue, VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaled,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaledSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaledCopyFree,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.unscaledCopyFreeSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.scaled,
    VeriTile.Bench.Repairs.IntScaledMatmul.Kernels.scaledSource,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.matmul_kernel_with_block_pointersKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.matmul_kernel_with_block_pointers_copy_freeKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.scaled_matmul_kernel_with_block_pointersKernel,
    VeriTile.Bench.Repairs.IntScaledMatmul.Body.scaled_matmul_kernel_with_block_pointers_shared_indicesKernel,
    ComputeKernel.surfaceBody,
    run, step, evalExpr, evalComputeOp, evalOp_unfold, evalOffsets, store, numeric,
    FP.Structural.bop, natLt, numericEq, ComputeDType.eraseDType, ofFloat, toFloat,
    FloatDType.numericDType, FloatDType.toTileDType,
    Region.cast, Option.bind, integralFloorDiv, integralMod,
    h.pidm, h.pidn, h.acc, h.memory, backend]
  try rfl
#axiomsClean prelude_actual
#axiomsClean epilogue_actual
#axiomsClean candidate_epilogue_actual
end
end VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
