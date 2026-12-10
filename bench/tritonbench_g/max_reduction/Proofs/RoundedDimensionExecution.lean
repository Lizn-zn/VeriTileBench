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

def stores (ov oi : RegionName) (M K BM : Nat) (s : State Ext)
    (v : Values Ext .real [BM]) (idx : Values Ext .nat [BM]) : State Ext :=
  let withValues := (TileShape.allIndices [BM]).foldl (fun state i =>
    if s.pids 0*BM+i.1.val<M then state.write ov ((s.pids 0*BM+i.1.val)*K+s.pids 1)
      (.mk .real (v i)) else state) s
  (TileShape.allIndices [BM]).foldl (fun state i =>
    if s.pids 0*BM+i.1.val<M then state.write oi ((s.pids 0*BM+i.1.val)*K+s.pids 1)
      (.mk .int ((idx i) : Int)) else state) withValues

theorem dimension_exec (r : Rounding) (plans : Plans) (inp ov oi : RegionName)
    (M N K BM BN : Nat) (s : State Ext) (hn : 0<BN) :
    ∃ final v idx, FP.Structural.exec (FP.ScalarReduction.algebra (algebraOf r plans) plans.sums) (max_kernel inp ov oi M N K BM BN) s=some final ∧
      final.mem=(stores ov oi M K BM s v idx).mem := by
  simp [max_kernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel_1Kernel, VeriTile.Bench.Repairs.MaxReduction.max_stage1_commutedKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel_2Kernel, VeriTile.Bench.Repairs.MaxReduction.max_stage2_complementKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel, VeriTile.Bench.Repairs.MaxReduction.max_dimension_commutedKernel, FP.Structural.exec,
    ComputeKernel.surfaceBody,run,step,evalExpr,evalComputeOp,evalOp_unfold,store,Option.bind,
    ComputeDType.eraseDType,numeric,bop,natLt,numericLt,Region.cast,FP.ScalarReduction.algebra,algebraOf,
    stores,TileShape.allIndices,TileShape.axisDim,TileShape.insertAxisIndex,toFloat,ofFloat,hn,Nat.ne_of_gt hn,
    State.setReg]
  all_goals simp only [←Int.natCast_mul,←Int.natCast_add,Int.toNat_natCast,Int.ofNat_lt]

  all_goals refine ⟨_,_,rfl⟩

theorem stores_frame (ov oi : RegionName) (M K BM : Nat) (s : State Ext)
    (v : Values Ext .real [BM]) (idx : Values Ext .nat [BM])
    (rg : RegionName) (off : Nat)
    (hv : rg≠ov ∨ ∀ j : TileIndex [BM],s.pids 0*BM+j.1.val<M → off≠(s.pids 0*BM+j.1.val)*K+s.pids 1)
    (hi : rg≠oi ∨ ∀ j : TileIndex [BM],s.pids 0*BM+j.1.val<M → off≠(s.pids 0*BM+j.1.val)*K+s.pids 1) :
    (stores ov oi M K BM s v idx).mem rg off=s.mem rg off := by
  unfold stores
  rw [State.masked_scatter_frame]
  · apply State.masked_scatter_frame
    exact hv.imp id (fun h j _ act=>h j act)
  · exact hi.imp id (fun h j _ act=>h j act)

#axiomsClean dimension_exec
#axiomsClean stores_frame
end
end VeriTile.Bench.Repairs.MaxReduction.RoundedFP
