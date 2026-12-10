import bench.tritonbench_g.f8_conversion_utils.FPEquiv
import bench.tritonbench_g.f8_conversion_utils.Proofs.LegacyFPEquiv
import bench.tritonbench_g.f8_conversion_utils.Proofs.SourceFrame
import bench.support.FP.Rounded.StrictLaunches
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.F8ConversionUtils.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem candidate_executes (M : Algebra Ext) (p : Source.Profile) (Y X : RegionName) (N B : Nat) (s : State Ext) :
    ∃ t,FP.Structural.exec M (Source.indexCommuted p Y X N B) s=some t ∧ t.mem=Source.memory M p Y X N B s := by
  cases Y;cases X;cases p
  all_goals
    simp +contextual [Source.indexCommuted,Source.toHalf,Source.toFP8,Body.toHalf,Body.toFP8,
      Body.kernel_f8_to_f16Kernel,Body.kernel_f8_to_f16_index_commutedKernel,Body.kernel_f16_to_f8Kernel,Body.kernel_f16_to_f8_index_commutedKernel,
      FP.Structural.exec,ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      numeric,natLt,bop,FP.Structural.store,Region.cast,ofFloat,toFloat,Source.memory,Source.stores,Source.cast,
      Source.Profile.input,Source.Profile.output,Source.Profile.twice,Option.bind,Nat.mul_comm,
      VeriTile.Bench.TritonBenchG.IsfiniteKernel.TypedBits.fold_writes_regs,
      VeriTile.Bench.TritonBenchG.IsfiniteKernel.TypedBits.fold_writes_mem]

theorem local_safe (M : Algebra Ext) (cand : Bool) (p : Source.Profile) (Y X : RegionName) (N B : Nat) (s : State Ext)
    (b : RegionName→Nat) (hx : ∀ j : Fin B,s.pids 0*B+j.val<N → s.pids 0*B+j.val<b X)
    (hy : ∀ j : Fin B,s.pids 0*B+j.val<N → s.pids 0*B+j.val<b Y) :
    TraceSafe M b (if cand then Source.indexCommuted p Y X N B else Source.kernel p Y X N B) s := by
  cases Y;cases X;cases p <;> cases cand
  all_goals
    simp [TraceSafe,Source.kernel,Source.indexCommuted,Source.toHalf,Source.toFP8,Body.toHalf,Body.toFP8,
      Body.kernel_f8_to_f16Kernel,Body.kernel_f8_to_f16_index_commutedKernel,Body.kernel_f16_to_f8Kernel,Body.kernel_f16_to_f8_index_commutedKernel,
      ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
      numeric,natLt,bop,FP.Structural.store,Region.cast,ofFloat,toFloat,Option.bind,Nat.mul_comm,
      Safety.traceSafeList_cons,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,
      Safety.safeOp_unfold,Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
      VeriTile.Bench.TritonBenchG.IsfiniteKernel.TypedBits.fold_writes_regs,
      VeriTile.Bench.TritonBenchG.IsfiniteKernel.TypedBits.fold_writes_mem]
  all_goals simp_all [Nat.mul_comm]

#axiomsClean candidate_executes
#axiomsClean local_safe
end
end VeriTile.Bench.Repairs.F8ConversionUtils.RoundedFP
