import bench.tritonbench_g.bmm_chunk_fwd.Proofs.RoundedOps
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.Cleanup
import bench.tritonbench_g.bmm_chunk_fwd.Proofs.NativeScheduleSafety

namespace VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open VeriTile.Bench.TritonBenchG.BmmChunkFwd
open KernelInterface
attribute [local simp 2000] FP.Structural.eval_truncDiv FP.Structural.eval_truncMod
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

theorem cleanup_match (r : Rounding) (plans : Plans) (p : Parameters) (s : State Ext) :
    exec (model r plans) (Kernels.clearUpperKernel p.Out p.shape.chunk (p.shape.chunks*p.shape.groups)) s =
    exec (engine (CleanupSource.algebra (model r plans) (.fin 0)))
      (Kernels.clearUpperKernel p.Out p.shape.chunk (p.shape.chunks*p.shape.groups)) s := by
  simp (config := {maxSteps := 400000}) [FP.Structural.exec,Kernels.clearUpperKernel,VeriTile.Bench.Repairs.BmmChunkFwd._clear_causal_upperKernel,
    ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,
    Option.bind,engine,Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,natLt,natLe,numericLt,numericLe,bop,ofFloat,toFloat,TileShape.axisDim,
    integralFloorDiv,integralMod,CleanupSource.algebra,FP.Structural.store,
    model,FP.ScalarReduction.algebra,algebraOf,Rounding.apply,Rounding.round_none_zero,
    show (0.0:ℝ)=0 by norm_num]
#axiomsClean cleanup_match

theorem actual_cleanup_safe (r : Rounding) (plans : Plans) (p : Parameters) (pid : Cleanup.PID (parameters p))
    (bounds : RegionName → Nat)
    (output : ∀ off,Cleanup.Upper (parameters p) off → off<bounds p.Out) (s : State Ext) :
    TraceSafe (model r plans) bounds
      (Kernels.clearUpperKernel p.Out p.shape.chunk (p.shape.chunks*p.shape.groups))
      (CleanupSource.atIndex (parameters p) s pid) := by
  simp (config := {maxSteps := 400000}) [TraceSafe,Kernels.clearUpperKernel,VeriTile.Bench.Repairs.BmmChunkFwd._clear_causal_upperKernel,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeAlg,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,engine,
    Algebra.withDefaultPrecision,resolvePrecision,ComputeDType.eraseDType,
    numeric,natLt,natLe,numericLt,numericLe,bop,ofFloat,toFloat,TileShape.axisDim,
    integralFloorDiv,integralMod,CleanupSource.atIndex,CleanupSource.algebra,FP.Structural.store,model,FP.ScalarReduction.algebra,algebraOf,
    GridIndex.toPids,Host.Call.grid,Cleanup.config,Grid.rank]
  let h := parameters p
  have ceiling : h.shape.chunk+64-1=h.shape.chunk+63 := by omega
  simp only [CleanupSource.addresses,Cleanup.active,Cleanup.row,Cleanup.column,
    Cleanup.offset,Cleanup.pid0,Cleanup.pid1,Cleanup.pid2,Host.cdiv,
    Nat.mul_add,Nat.add_mul,Nat.mul_assoc,Nat.add_assoc,and_assoc,ceiling]
  have hcdiv : Int.tdiv ((h.shape.chunk : Int)+63) 64 =
      (Host.cdiv h.shape.chunk 64 : Int) := by
    simpa only [Host.cdiv,ceiling,show (64 : Int)-1=63 by decide] using
      (ControlArithmetic.cdiv_signed_int h.shape.chunk 64)
  have row_cast (i : Fin 32) :
      (Cleanup.pid0 pid : Int)/(Host.cdiv h.shape.chunk 64 : Int)*32+(i.val : Int) =
        (Cleanup.row h pid i : Int) := by
    simp [Cleanup.row,Cleanup.pid0]
  have col_cast (j : Fin 64) :
      (Cleanup.pid0 pid : Int).tmod (Host.cdiv h.shape.chunk 64 : Int)*64+(j.val : Int) =
        (Cleanup.column h pid j : Int) := by
    simp [Cleanup.column,Cleanup.pid0,Int.tmod_eq_emod_of_nonneg (Int.natCast_nonneg _)]
  have offset_cast (i : Fin 32) (j : Fin 64) :
      Int.toNat (((Cleanup.pid1 pid : Int)*(h.shape.chunks*h.shape.groups : Int)+(Cleanup.pid2 pid : Int))*
        (h.shape.chunk : Int)*(h.shape.chunk : Int)+(Cleanup.row h pid i : Int)*(h.shape.chunk : Int)+
        (Cleanup.column h pid j : Int))=Cleanup.offset h pid i j := by
    have eq : ((Cleanup.pid1 pid : Int)*(h.shape.chunks*h.shape.groups : Int)+(Cleanup.pid2 pid : Int))*
        (h.shape.chunk : Int)*(h.shape.chunk : Int)+(Cleanup.row h pid i : Int)*(h.shape.chunk : Int)+
        (Cleanup.column h pid j : Int)=(Cleanup.offset h pid i j : Int) := by
      simp [Cleanup.offset,Cleanup.pid1,Cleanup.pid2,Nat.add_mul]
      ring
    rw [eq];rfl
  intro i j hr hc upper
  change (Cleanup.pid0 pid : Int)/(((h.shape.chunk : Int)+63).tdiv 64)*32+(i.val : Int)<(h.shape.chunk : Int) at hr
  change (Cleanup.pid0 pid : Int).tmod (((h.shape.chunk : Int)+63).tdiv 64)*64+(j.val : Int)<(h.shape.chunk : Int) at hc
  change (Cleanup.pid0 pid : Int)/(((h.shape.chunk : Int)+63).tdiv 64)*32+(i.val : Int)<
    (Cleanup.pid0 pid : Int).tmod (((h.shape.chunk : Int)+63).tdiv 64)*64+(j.val : Int) at upper
  have active : Cleanup.active h pid i j := by
    try simp only [hcdiv,row_cast,col_cast,Int.ofNat_lt] at hr hc upper
    exact ⟨hr,hc,upper⟩
  have bounded := output _ ((Cleanup.image h _).mp
    ((Cleanup.member h _).mpr ⟨pid,i,j,active,rfl⟩))
  have address : Int.toNat (((Cleanup.pid1 pid : Int)*(h.shape.chunks*h.shape.groups : Int)+
      (Cleanup.pid2 pid : Int))*(h.shape.chunk : Int)*(h.shape.chunk : Int)+
      ((Cleanup.pid0 pid : Int)/((h.shape.chunk : Int)+63).tdiv 64*32+(i.val : Int))*(h.shape.chunk : Int)+
      ((Cleanup.pid0 pid : Int).tmod (((h.shape.chunk : Int)+63).tdiv 64)*64+(j.val : Int)))=
        Cleanup.offset h pid i j := by
    rw [hcdiv,row_cast i,col_cast j]
    exact offset_cast i j
  change Int.toNat (((Cleanup.pid1 pid : Int)*(h.shape.chunks*h.shape.groups : Int)+
      (Cleanup.pid2 pid : Int))*(h.shape.chunk : Int)*(h.shape.chunk : Int)+
      ((Cleanup.pid0 pid : Int)/((h.shape.chunk : Int)+63).tdiv 64*32+(i.val : Int))*(h.shape.chunk : Int)+
      ((Cleanup.pid0 pid : Int).tmod (((h.shape.chunk : Int)+63).tdiv 64)*64+(j.val : Int)))<bounds h.Out
  rw [address]
  exact bounded

#axiomsClean actual_cleanup_safe
end
end VeriTile.Bench.Repairs.BmmChunkFwd.RoundedFP
