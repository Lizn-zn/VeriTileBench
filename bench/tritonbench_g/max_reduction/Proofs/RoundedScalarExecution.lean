import bench.tritonbench_g.max_reduction.FPEquiv
import bench.tritonbench_g.max_reduction.Proofs.AccessSafety
import bench.support.FP.Rounded.Roundings
namespace VeriTile.Bench.Repairs.MaxReduction.RoundedFP
open VeriTile Triton FP.Structural RoundedExt
noncomputable section
open scoped VeriTile.Spec
set_option maxHeartbeats 12000000
set_option maxRecDepth 24000
set_option linter.unusedSimpArgs false

/-- Actual scalar reduction callbacks, including load rounding, are unchanged
by the two index/mask edits.  Only success and the single-cell write map
are needed; no replacement reduction engine is introduced. -/
theorem stage1_exec (A : Algebra Ext) (inp mid : RegionName)
    (N B : Nat) (s : State Ext) (hb : 0<B) :
    ∃ final value,FP.Structural.exec A (max_kernel_1Kernel inp mid N B) s=some final ∧
      final.mem=(s.write mid (s.pids 0) (.mk .real value)).mem := by
  simp [max_kernel_1Kernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel_1Kernel, VeriTile.Bench.Repairs.MaxReduction.max_stage1_commutedKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel_2Kernel, VeriTile.Bench.Repairs.MaxReduction.max_stage2_complementKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel, VeriTile.Bench.Repairs.MaxReduction.max_dimension_commutedKernel, FP.Structural.exec,
    ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,store,Option.bind,
    ComputeDType.eraseDType,numeric,bop,natLt,numericLt,Region.cast,
    TileShape.allIndices,TileShape.axisDim,hb,State.write,State.setReg]
  all_goals simp only [←Int.natCast_mul,←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt]
  all_goals refine ⟨_,rfl⟩

theorem stage2_exec (A : Algebra Ext) (inp out : RegionName)
    (N B : Nat) (s : State Ext) (hb : 0<B) :
    ∃ final value,FP.Structural.exec A (max_kernel_2Kernel inp out N B) s=some final ∧
      final.mem=(s.write out 0 (.mk .real value)).mem := by
  simp [max_kernel_2Kernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel_1Kernel, VeriTile.Bench.Repairs.MaxReduction.max_stage1_commutedKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel_2Kernel, VeriTile.Bench.Repairs.MaxReduction.max_stage2_complementKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel, VeriTile.Bench.Repairs.MaxReduction.max_dimension_commutedKernel, FP.Structural.exec,
    ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,store,Option.bind,
    ComputeDType.eraseDType,numeric,bop,natLt,numericLt,Region.cast,
    TileShape.allIndices,TileShape.axisDim,hb,State.write,State.setReg]
  refine ⟨_,rfl⟩

#axiomsClean stage1_exec
#axiomsClean stage2_exec
end
end VeriTile.Bench.Repairs.MaxReduction.RoundedFP
