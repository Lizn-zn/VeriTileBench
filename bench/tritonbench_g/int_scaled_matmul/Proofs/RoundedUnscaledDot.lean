import bench.tritonbench_g.int_scaled_matmul.FPEquiv
import bench.tritonbench_g.int_scaled_matmul.Proofs.LegacyFPEquiv
import bench.tritonbench_g.int_scaled_matmul.Proofs.SaturatingTile
import bench.support.FP.Rounded.BackendCongruence
import bench.support.FP.Rounded.StrictLaunches


/-! The actual rounded integer dot checks its signed-8 operands. The source signed-byte loads establish this check at every reached dot, so the old opaque integer result remains valid. -/
namespace VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Revision001 BlockWord Safety
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def Good (M : Algebra Ext) : Prop :=
  ∀ {batch : TileShape} {m k n : Nat} (o : DotOptions)
    (a : Values Ext .int (batch++[m,k])) (b : Values Ext .int (batch++[k,n])),
    FP.IntegerDot.supported o → FP.IntegerDot.valid a → FP.IntegerDot.valid b →
    M.integerDot o a b = some (fun i => (FP.IntegerDot.wordDot batch a b i).toInt)

theorem good_rounded (r : Rounding) (plans : Plans) :
    Good (RoundedKernelPair.backend r plans) := by
  intro batch m k n o a b ho ha hb
  simp [RoundedKernelPair.backend,FP.ScalarReduction.algebra,algebraOf,ho,ha,hb]

private theorem wrapValid {shape : TileShape} (a : Values Ext .int shape) :
    FP.IntegerDot.valid (α:=Ext) (shape:=shape) (fun i=>wrap 8 (a i)) :=
  fun _=>SaturatingTile.wrap_signed8 _

private theorem wrapExpanded (x : Int) :
    (if 2 * ((x % 256).toNat % 256) < 256 then
      max (x % 256) 0 % 256 else max (x % 256) 0 % 256 - 256) = wrap 8 x := by
  simpa [IntegerExpr.signedBits,wrap] using signedBits_int_mod 8 x

private theorem good_dot (M : Algebra Ext) (good : Good M) {m k n : Nat}
    (a : Values Ext .int [m,k]) (b : Values Ext .int [k,n]) :
    M.integerDot (batch:=[]) {} (fun i=>wrap 8 (a i)) (fun i=>wrap 8 (b i)) =
      some (fun i => (FP.IntegerDot.wordDot [] (fun i=>wrap 8 (a i)) (fun i=>wrap 8 (b i)) i).toInt) :=
  good (batch:=[]) {} _ _ (by simp [FP.IntegerDot.supported]) (wrapValid a) (wrapValid b)

theorem body_run (M : Algebra Ext) (good : Good M) (p : Parameters) (s : State Ext) :
    run (BlockWord.backend M) (body p) s = run M (body p) s := by
  cases ha : s.regs .blockPtr [p.blockRows,p.blockInner] "a_block_ptr" <;>
    cases hb : s.regs .blockPtr [p.blockInner,p.blockColumns] "b_block_ptr" <;>
    cases hc : s.regs .int [p.blockRows,p.blockColumns] "accumulator"
  all_goals
    simp [body, originalBody, original, int_scaled_matmul_matmul_surface,
      Kernels.unscaled,Kernels.unscaledSource,Body.matmul_kernel_with_block_pointersKernel,
      ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,eval_intToSigned,
      evalOffsets,store,numeric,bop,natLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
      FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,
      integralMod,ha,hb,hc,BlockWord.backend,boundaryZero,wrapExpanded,good_dot M good]
  unfold Good at good
  simp [good,FP.IntegerDot.supported,FP.IntegerDot.valid,SaturatingTile.wrap_signed8,
    ha,hb,hc,State.setReg,Option.bind,bind,bop,wrapExpanded,Broadcast.leftIndex,Broadcast.rightIndex]
  try rfl

theorem body_safe (M : Algebra Ext) (good : Good M) (p : Parameters) (s : State Ext) (bounds : RegionName→Nat) :
    traceSafeList (BlockWord.backend M) bounds (body p) s ↔ traceSafeList M bounds (body p) s := by
  cases ha : s.regs .blockPtr [p.blockRows,p.blockInner] "a_block_ptr" <;>
    cases hb : s.regs .blockPtr [p.blockInner,p.blockColumns] "b_block_ptr" <;>
    cases hc : s.regs .int [p.blockRows,p.blockColumns] "accumulator"
  all_goals
    simp [body, originalBody, original, int_scaled_matmul_matmul_surface,
      Kernels.unscaled,Kernels.unscaledSource,Body.matmul_kernel_with_block_pointersKernel,
      ComputeKernel.surfaceBody,traceSafeList_unfold,stepSafe_unfold,safeExpr_unfold,safeCompute_unfold,
      safeOp_unfold,safeAddress_unfold,safeMask_unfold,addressSafe_unfold,maskActive_unfold,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,eval_intToSigned,
      evalOffsets,store,numeric,bop,natLt,numericEq,ComputeDType.eraseDType,ofFloat,toFloat,
      FloatDType.numericDType,FloatDType.toTileDType,Region.cast,Option.bind,integralFloorDiv,
      integralMod,ha,hb,hc,BlockWord.backend,boundaryZero,wrapExpanded,good_dot M good]
  all_goals unfold Good at good
  all_goals simp [good,FP.IntegerDot.supported,FP.IntegerDot.valid,SaturatingTile.wrap_signed8,
    ha,hb,hc,State.setReg,Option.bind,bind,bop,wrapExpanded,Broadcast.leftIndex,Broadcast.rightIndex]
  all_goals try rfl

#axiomsClean good_rounded
#axiomsClean body_run
#axiomsClean body_safe
end
end VeriTile.Bench.Repairs.IntScaledMatmul.RoundedFP
