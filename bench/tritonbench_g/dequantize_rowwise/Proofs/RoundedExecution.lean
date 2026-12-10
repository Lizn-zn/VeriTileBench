import bench.tritonbench_g.dequantize_rowwise.FPEquiv
import bench.tritonbench_g.dequantize_rowwise.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings
import VeriTile.Triton.Float.MaskedScatter
namespace VeriTile.Bench.Repairs.DequantizeRowwise.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
open scoped VeriTile.Spec
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem local_safe (M : Algebra Ext) (p : Parameters) (pid : Nat) (s : State Ext) (b : RegionName→Nat)
    (hp : s.pids 0=pid) (hx : ∀ j : Fin p.width, j.val<p.cols→pid*p.cols+j.val<b xRegion)
    (hs : pid<b scaleRegion) (hy : ∀ j : Fin p.width, j.val<p.cols→pid*p.cols+j.val<b outRegion) :
    TraceSafe M b (kernel p) s := by
  simp [TraceSafe,kernel,source,_dequantize_rowwise_repairedKernel,arguments,ComputeKernel.withScalarArguments,
    ScalarArgument.statement,ScalarArgument.fp32,ScalarArgument.integer,ComputeKernel.surfaceBody,
    Safety.traceSafeList_cons,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,natLt,bop,ofFloat,toFloat,
    ComputeDType.eraseDType,Region.cast,store,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,hp,
    State.setReg_ne_name,State.setReg_same]
  refine ⟨?_,hs,?_⟩
  · intro j hj
    have e : Int.toNat ((pid : Int)*p.cols+j.val)=pid*p.cols+j.val := by norm_cast
    rw [e]; exact hx j hj
  · intro j hj
    have e : Int.toNat ((pid : Int)*p.cols+j.val)=pid*p.cols+j.val := by norm_cast
    rw [e]; exact hy j hj

theorem candidate_safe (M : Algebra Ext) (p : Parameters) (pid : Nat) (s : State Ext) (b : RegionName→Nat)
    (hp : s.pids 0=pid) (hx : ∀ j : Fin p.width, j.val<p.cols→pid*p.cols+j.val<b xRegion)
    (hs : pid<b scaleRegion) (hy : ∀ j : Fin p.width, j.val<p.cols→pid*p.cols+j.val<b outRegion) :
    TraceSafe M b (indexCommutedKernel p) s := by
  simp [TraceSafe,indexCommutedKernel,indexCommutedSource,_dequantize_rowwise_index_commutedKernel,arguments,ComputeKernel.withScalarArguments,
    ScalarArgument.statement,ScalarArgument.fp32,ScalarArgument.integer,ComputeKernel.surfaceBody,
    Safety.traceSafeList_cons,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
    step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,natLt,bop,ofFloat,toFloat,
    ComputeDType.eraseDType,Region.cast,store,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,hp,Int.mul_comm,
    State.setReg_ne_name,State.setReg_same]
  refine ⟨?_,hs,?_⟩
  · intro j hj
    have e : Int.toNat ((pid : Int)*p.cols+j.val)=pid*p.cols+j.val := by norm_cast
    rw [e]; exact hx j hj
  · intro j hj
    have e : Int.toNat ((pid : Int)*p.cols+j.val)=pid*p.cols+j.val := by norm_cast
    rw [e]; exact hy j hj

theorem local_frame (M : Algebra Ext) (p : Parameters) (pid : Nat) (s t : State Ext)
    (hp : s.pids 0=pid) (ran : FP.Structural.exec M (kernel p) s=some t) (r : RegionName) (off : Nat)
    (outside : r≠outRegion ∨ ∀ j : Fin p.width,j.val<p.cols → off ≠ pid*p.cols+j.val) :
    t.mem r off=s.mem r off := by
  simp [FP.Structural.exec,kernel,source,_dequantize_rowwise_repairedKernel,arguments,ComputeKernel.withScalarArguments,
    ScalarArgument.statement,ScalarArgument.fp32,ScalarArgument.integer,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,evalOffsets,numeric,numericLt,numericEq,natLt,bop,ofFloat,toFloat,
    ComputeDType.eraseDType,Region.cast,store,Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,hp,
    State.setReg_ne_name,State.setReg_same] at ran
  subst t
  rw [State.masked_scatter_eq_filter,State.scatter_frame]
  · rfl
  · rcases outside with h | h
    · exact Or.inl h
    · right
      intro j mem
      obtain ⟨_,hj⟩:= List.mem_filter.mp mem
      exact h j.1 (by simpa using hj)

#axiomsClean local_safe
#axiomsClean candidate_safe
#axiomsClean local_frame
end
end VeriTile.Bench.Repairs.DequantizeRowwise.RoundedFP
