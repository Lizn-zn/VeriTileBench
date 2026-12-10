import bench.tritonbench_g.cross_entropy2.FPEquiv
import bench.tritonbench_g.cross_entropy2.Proofs.LegacyFPEquiv

namespace VeriTile.Bench.Repairs.CrossEntropy2.Actual
open VeriTile Triton FP.Structural KernelNative
noncomputable section
set_option maxHeartbeats 12000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

theorem backward_safe (M : Algebra α) (p : Parameters) (initial : State α)
    (values : RuntimeArgs.Values α) (abi : RuntimeArgs.Bound p initial values)
    (bounds : RegionName → Nat)
    (label : p.labelsBase+initial.pids 0<bounds (Region.cast p.labels))
    (upstream : target p initial≠p.ignored →
      p.upstreamBase+initial.pids 0*p.upstreamStride<bounds p.upstream)
    (logits : ∀ lane : Fin p.block, initial.pids 1*p.block+lane.val<p.cols →
      p.logitsBase+initial.pids 0*p.logitsStride+(initial.pids 1*p.block+lane.val)<bounds p.logits)
    (lse : p.lseBase+initial.pids 0<bounds p.lse)
    (gradient : ∀ lane : Fin p.block, initial.pids 1*p.block+lane.val<p.cols →
      p.gradientBase+initial.pids 0*p.gradientStride+(initial.pids 1*p.block+lane.val)<bounds p.gradient) :
    TraceSafe M bounds (backwardSyntax p) initial := by
  change p.labelsBase+initial.pids 0<bounds {name := p.labels.name} at label
  cases hs : p.hasSmoothing
  all_goals by_cases owner : ownsTarget p initial
  all_goals by_cases ignored : target p initial=p.ignored
  all_goals
    have upstreamBound := upstream
    simp only [target,Region.cast] at upstreamBound
    simp only [ownsTarget,target,Region.cast] at owner
    simp only [target,Region.cast] at ignored
    simp [TraceSafe,backwardSyntax,cross_entropy_bwd_kernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,hs,ComputeKernel.surfaceBody,
      Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,
      Safety.safeOp,Safety.safeOp_unfold,Safety.safeAddress,Safety.safeMask,
      Safety.addressSafe,Safety.maskActive,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      ComputeDType.eraseDType,
      numeric,numericEq,natLt,numericLt,numericLe,bop,ofFloat,toFloat,Region.cast,
      State.setReg,FP.Structural.store,TileShape.axisDim,Function.comp_def,
      abi.logitScale,abi.smoothing,abi.squareScale,abi.totalClasses,
      owner,ignored,label,lse,upstreamBound]
    exact ⟨logits,gradient⟩


theorem forward_safe (M : Algebra α) (p : Parameters) (initial : State α)
    (positive : 0<p.block) (separate : p.lse≠p.logits) (values : RuntimeArgs.Values α)
    (abi : RuntimeArgs.Bound p initial values) (bounds : RegionName → Nat)
    (label : p.labelsBase+initial.pids 0<bounds (Region.cast p.labels))
    (logits : ∀ lane : Fin p.block, initial.pids 1*p.block+lane.val<p.cols →
      p.logitsBase+initial.pids 0*p.logitsStride+(initial.pids 1*p.block+lane.val)<bounds p.logits)
    (gather : owns p initial →
      p.logitsBase+initial.pids 0*p.logitsStride+(target p initial-p.classStart).toNat<bounds p.logits)
    (lse : p.lseBase+initial.pids 1*p.rows+initial.pids 0<bounds p.lse)
    (loss : p.lossBase+initial.pids 1*p.rows+initial.pids 0<bounds p.loss)
    (zloss : p.zLossBase+initial.pids 1*p.rows+initial.pids 0<bounds p.zLoss) :
    TraceSafe M bounds (forwardSyntax p) initial := by
  change p.labelsBase+initial.pids 0<bounds {name := p.labels.name} at label
  classical
  cases hs : p.hasSmoothing <;> cases sp : p.split
  all_goals by_cases owner : ownsTarget p initial
  all_goals by_cases ignored : target p initial=p.ignored
  all_goals by_cases hit : owns p initial
  all_goals
    have condition := hit
    simp only [owns,lt_min_iff,target,Region.cast] at condition
    simp only [ownsTarget,target,Region.cast] at owner
    simp only [target,Region.cast] at ignored
    simp [TraceSafe,forwardSyntax,cross_entropy_fwd_kernel,ComputeKernel.withScalarArguments,ScalarArgument.statement,ScalarArgument.integer,hs,sp,ComputeKernel.surfaceBody,
      Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,
      Safety.safeOp,Safety.safeOp_unfold,Safety.safeAddress,Safety.safeMask,
      Safety.addressSafe,Safety.maskActive,
      run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
      ComputeDType.eraseDType,numeric,numericEq,natLt,numericLt,numericLe,bop,ofFloat,toFloat,Region.cast,
      State.setReg,FP.Structural.store,TileShape.axisDim,positive,Function.comp_def,
      abi.logitScale,abi.smoothing,abi.squareScale,abi.totalClasses,State.write,separate,separate.symm,
      owner,ignored,condition,label,lse,loss,zloss,logits]
    all_goals first | exact logits | exact gather hit | exact ⟨logits,gather hit⟩

#axiomsClean backward_safe
#axiomsClean forward_safe
end
end VeriTile.Bench.Repairs.CrossEntropy2.Actual
