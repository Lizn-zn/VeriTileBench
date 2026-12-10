import bench.tritonbench_g.max_reduction.FPEquiv
import VeriTile.Triton.Float.StructuralSafety

namespace VeriTile.Bench.Repairs.MaxReduction.RoundedFP
open VeriTile Triton FP.Structural RoundedExt PublicIO
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false


theorem stage_safe (A : Algebra Ext) (second candidate : Bool) (inp out : RegionName)
    (N B : Nat) (hb : 0<B) (s : State Ext) (bounds : RegionName→Nat)
    (hi : ∀ j : Fin B,stageStart second B (s.pids 0)+j.val<N →
      stageStart second B (s.pids 0)+j.val<bounds inp)
    (ho : stageOutput second (s.pids 0)<bounds out) :
    TraceSafe A bounds (stageSource second candidate inp out N B) s := by
  cases second <;> cases candidate <;>
    simp [stageSource,max_kernel_1Kernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel_1Kernel, VeriTile.Bench.Repairs.MaxReduction.max_stage1_commutedKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel_2Kernel, VeriTile.Bench.Repairs.MaxReduction.max_stage2_complementKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel, VeriTile.Bench.Repairs.MaxReduction.max_dimension_commutedKernel, max_stage1_commutedKernel,max_kernel_2Kernel, max_stage2_complementKernel, TraceSafe,
      ComputeKernel.surfaceBody,Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
      Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
      Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,store,Option.bind,
      ComputeDType.eraseDType,numeric,bop,natLt,natLe,numericLt,numericLe,Region.cast,
      TileShape.axisDim,hb,State.setReg,
      Nat.mul_comm,Nat.not_le,stageStart,stageOutput] at *
  all_goals try simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Int.ofNat_lt, Nat.mul_comm] at *
  all_goals exact ⟨hi,ho⟩

theorem dimension_safe (r : Rounding) (plans : Plans) (candidate : Bool) (inp ov oi : RegionName)
    (M N K BM BN : Nat) (hn : 0<BN) (s : State Ext) (bounds : RegionName→Nat)
    (hi : ∀ i : Fin BM,∀ j : Fin BN,s.pids 0*BM+i.val<M → j.val<N →
      (s.pids 0*BM+i.val)*N*K+j.val*K+s.pids 1<bounds inp)
    (hv : ∀ i : Fin BM,s.pids 0*BM+i.val<M → (s.pids 0*BM+i.val)*K+s.pids 1<bounds ov)
    (hx : ∀ i : Fin BM,s.pids 0*BM+i.val<M → (s.pids 0*BM+i.val)*K+s.pids 1<bounds oi) :
    TraceSafe (FP.ScalarReduction.algebra (algebraOf r plans) plans.sums) bounds
      (if candidate then max_dimension_commutedKernel inp ov oi M N K BM BN else MaxReduction.max_kernel inp ov oi M N K BM BN) s := by
  cases candidate <;>
    simp [MaxReduction.max_kernel,max_dimension_commutedKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel_1Kernel, VeriTile.Bench.Repairs.MaxReduction.max_stage1_commutedKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel_2Kernel, VeriTile.Bench.Repairs.MaxReduction.max_stage2_complementKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel, VeriTile.Bench.Repairs.MaxReduction.max_dimension_commutedKernel, TraceSafe,ComputeKernel.surfaceBody,
      Safety.traceSafeList_unfold,Safety.stepSafe_unfold,
      Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
      Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
      Safety.maskActive_unfold,run,step,evalExpr,evalComputeOp,evalOp_unfold,store,Option.bind,
      ComputeDType.eraseDType,numeric,bop,natLt,natLe,numericLt,numericLe,Region.cast,
      FP.ScalarReduction.algebra,algebraOf,TileShape.axisDim,
      TileShape.insertAxisIndex,toFloat,ofFloat,hn,Nat.ne_of_gt hn,State.setReg,Nat.mul_comm] at *
  all_goals try simp only [← Int.natCast_mul, ← Int.natCast_add, Int.toNat_natCast, Int.ofNat_lt, Nat.mul_comm] at *
  all_goals exact ⟨hi,hv,hx⟩

#axiomsClean stage_safe
#axiomsClean dimension_safe
end
end VeriTile.Bench.Repairs.MaxReduction.RoundedFP
