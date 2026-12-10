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

private theorem scalar_mul (a b : Nat) :
    bop (fun x y : Nat => x * y) Broadcast.nil
      (fun _ : TileIndex [] => a) (fun _ : TileIndex [] => b) =
      (fun _ : TileIndex [] => a * b) := rfl

private theorem scalar_mul_int (a b : Int) :
    bop (fun x y : Int => x * y) Broadcast.nil
      (fun _ : TileIndex [] => a) (fun _ : TileIndex [] => b) =
      (fun _ : TileIndex [] => a * b) := rfl

private theorem lane_lt (N B : Nat) :
    bop (fun a b : Nat => decide (a < b)) Broadcast.scalarR
      (fun i : TileIndex [B] => i.1.val) (fun _ : TileIndex [] => N) =
      (fun i : TileIndex [B] => decide (i.1.val < N)) := rfl

private theorem lane_lt_int (N B : Nat) :
    bop (fun a b : Int => decide (a < b)) Broadcast.scalarR
      (fun i : TileIndex [B] => (i.1.val:Int)) (fun _ : TileIndex [] => (N:Int)) =
      (fun i : TileIndex [B] => !decide (N ≤ i.1.val)) := by
  funext i
  simp only [bop,Broadcast.leftIndex,Broadcast.rightIndex,Int.ofNat_lt]
  by_cases h : i.1.val < N
  · simp [h,show ¬ (N ≤ i.1.val) by omega]
  · simp [h,show N ≤ i.1.val by omega]

theorem stage2_same_run (A : Algebra Ext) (inp out : RegionName)
    (N B : Nat) (s : State Ext) :
    FP.Structural.exec A (max_kernel_2Kernel inp out N B) s =
      FP.Structural.exec A (max_stage2_complementKernel inp out N B) s := by
  simp [max_kernel_1Kernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel_1Kernel, VeriTile.Bench.Repairs.MaxReduction.max_stage1_commutedKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel_2Kernel, VeriTile.Bench.Repairs.MaxReduction.max_stage2_complementKernel, VeriTile.Bench.Repairs.MaxReduction.max_kernel, VeriTile.Bench.Repairs.MaxReduction.max_dimension_commutedKernel, max_stage1_commutedKernel, FP.Structural.exec,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    ComputeDType.eraseDType,numeric,bop,natLt,natLe,numericLt,numericLe,Region.cast,scalar_mul,scalar_mul_int,lane_lt,State.setReg,Nat.mul_comm,Int.mul_comm,Nat.not_le,Int.not_le,lane_lt_int]

#axiomsClean stage2_same_run
end
end VeriTile.Bench.Repairs.MaxReduction.RoundedFP
