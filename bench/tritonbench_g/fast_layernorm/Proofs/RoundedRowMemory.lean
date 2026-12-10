import bench.tritonbench_g.fast_layernorm.FPEquiv
import bench.tritonbench_g.fast_layernorm.Proofs.IOPair
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.FastLayernorm.RoundedFP
open VeriTile Triton FP.Structural RoundedExt KernelMemory KernelRows
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem forward_memory (r : Rounding) (plans : Plans) (N B : Nat) (eps : ℝ) (bias : Bool) (u : State Ext) :
    ∃ v, FP.Structural.exec (RoundedKernelPair.backend r plans) (forwardKernel "y" "x" "w" "b" "r" "mu" N B eps bias) u=some v ∧
      v.mem=forwardHeap (RoundedKernelPair.backend r plans) N B eps bias u := by
  have zero (p : Option ComputeDType) (d : FloatDType) : (RoundedKernelPair.backend r plans).literal p d 0 = .fin 0 := r.round_none_zero p d
  cases bias
  all_goals
    simp [forwardKernel,layernorm_forwardKernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,ScalarArgument.fp32,ComputeKernel.surfaceBody,FP.Structural.exec,run,step,evalExpr,evalComputeOp,
      evalOp_unfold,Option.bind,ComputeDType.eraseDType,
      numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,State.setReg,FP.Structural.store,
      TileShape.axisDim,TileShape.eraseAxis,TileShape.insertAxisIndex,
      forwardHeap,raw,KernelReference.output,KernelReference.savedMean,KernelReference.savedInverse,
      KernelReference.centered,KernelReference.mean,KernelReference.inverse,KernelReference.reduce,
      KernelReference.input,KernelReference.loaded,KernelReference.count,KernelReference.literal,KernelReference.cast,KernelReference.add,
      KernelReference.sub,KernelReference.mul,KernelReference.div,fold_mem,
      ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex,zero]
    <;> dsimp only [State.write,update]
    <;> norm_num
    <;> (simp only [←Int.natCast_mul,Int.toNat_natCast,zero]; try rfl)

theorem backward_memory (r : Rounding) (plans : Plans) (N B : Nat) (u : State Ext) :
    ∃ v, FP.Structural.exec (RoundedKernelPair.backend r plans) (backwardKernel "dx" "dy" "x" "w" "r" "mu" N B) u=some v ∧
      v.mem=backwardHeap (RoundedKernelPair.backend r plans) N B u := by
  have zero (p : Option ComputeDType) (d : FloatDType) : (RoundedKernelPair.backend r plans).literal p d 0 = .fin 0 := r.round_none_zero p d
  simp [backwardKernel,layernorm_backwardKernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,ComputeKernel.surfaceBody,FP.Structural.exec,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,ComputeDType.eraseDType,
    numeric,natLt,numericLt,numericLe,numericEq,bop,Region.cast,State.setReg,FP.Structural.store,
    TileShape.axisDim,TileShape.eraseAxis,TileShape.insertAxisIndex,
    backwardHeap,raw,KernelReference.gradient,KernelReference.normalized,KernelReference.weighted,
    KernelReference.product,KernelReference.reduce,KernelReference.input,KernelReference.loaded,KernelReference.count,KernelReference.literal,
    KernelReference.cast,KernelReference.add,KernelReference.sub,KernelReference.mul,KernelReference.div,
    fold_mem,ofFloat,toFloat,Broadcast.leftIndex,Broadcast.rightIndex,zero]
  <;> (try dsimp only [State.write,update])
  <;> norm_num
  <;> (simp only [←Int.natCast_mul,Int.toNat_natCast,zero]; try rfl)

#axiomsClean forward_memory
#axiomsClean backward_memory
end
end VeriTile.Bench.Repairs.FastLayernorm.RoundedFP
