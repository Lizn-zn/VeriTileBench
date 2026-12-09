import bench.tritonbench_g.chunked_cumsum_fwd.Proofs.PairSafety
import bench.support.FP.Rounded.Roundings
import bench.support.FP.Rounded.StrictLaunches

/-! Actual same-backend local source rewrite; successful whole-grid execution
and the original exact-cell observations remain separate obligations. -/
namespace VeriTile.Bench.Repairs.ChunkedCumsumFwd.RoundedSourcePair
open VeriTile Triton FP.Structural RoundedExt
open Kernel Kernel.Math Kernel.Scalar PairSource
noncomputable section
set_option maxHeartbeats 4000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

def MulComm (M : Algebra Ext) : Prop := ∀ a b,
  M.binary (some .fp32) .real .mul a b=M.binary (some .fp32) .real .mul b a

theorem rounded_mul_comm (r : Rounding) (plans : Plans) : MulComm (RoundedKernelPair.backend r plans) := by
  intro x y
  change r.apply none (some .fp32) .real (x.mul y)=r.apply none (some .fp32) .real (y.mul x)
  have h : x.mul y=y.mul x := by
    cases x <;> cases y <;> simp [Ext.mul,Ext.isZero,Ext.positive,mul_comm,Bool.or_comm,Bool.beq_comm]
  rw [h]

theorem update_run (M : Algebra Ext) (comm : MulComm M) (c : Geometry) (s : State Ext) :
    run M [updateStmt c Bool.false] s=run M [updateStmt c Bool.true] s := by
  cases hd : s.regs .real [c.BH,c.BC] "dt" <;>
    cases ha : s.regs .real [c.BH] "A" <;>
    simp [updateStmt,run,FP.Structural.step,evalExpr,evalComputeOp,evalOp_unfold,
      hd,ha,FP.Structural.bop,numeric,ComputeDType.eraseDType,Broadcast.leftIndex,Broadcast.rightIndex,
      Option.bind,TileShape.dropInsertedIndex]
  congr 1
  funext i
  exact comm _ _

theorem update_safe (M : Algebra Ext) (c : Geometry) (bounds : RegionName→Nat) (s : State Ext)
    (reverse : Bool) : Safety.traceSafeList M bounds [updateStmt c reverse] s := by
  apply Safety.traceSafeList_cons_intro
  · cases reverse <;> simp [updateStmt,Safety.stepSafe_unfold,Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold]
  · intro t _; exact Safety.traceSafeList_nil M bounds t

theorem kernel_congr (M : Algebra Ext) (comm : MulComm M) (c : Geometry)
    (hasBias useSoftplus : Bool) (s : State Ext) :
    exec M (kernel c hasBias useSoftplus) s=exec M (candidateKernel c hasBias useSoftplus) s ∧
    ∀ bounds,TraceSafe M bounds (kernel c hasBias useSoftplus) s ↔
       TraceSafe M bounds (candidateKernel c hasBias useSoftplus) s := by
  constructor
  · change run M (kernel c hasBias useSoftplus).surfaceBody s =
      run M (candidateKernel c hasBias useSoftplus).surfaceBody s
    rw [original_body,candidate_body,List.append_assoc,List.append_assoc,run_append,run_append]
    congr 1
    funext t
    rw [run_append,run_append,update_run M comm]
  · intro bounds
    unfold FP.Structural.TraceSafe
    rw [original_body,candidate_body,List.append_assoc,List.append_assoc,
      Safety.traceSafeList_append,Safety.traceSafeList_append]
    apply and_congr_right
    intro _
    apply forall_congr'
    intro t
    apply imp_congr_right
    intro _
    rw [Safety.traceSafeList_append,Safety.traceSafeList_append,update_run M comm]
    simp [update_safe]

#axiomsClean rounded_mul_comm
#axiomsClean kernel_congr
end
end VeriTile.Bench.Repairs.ChunkedCumsumFwd.RoundedSourcePair
