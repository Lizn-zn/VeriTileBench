import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtRouteMemory
import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtUniform

namespace VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile.Triton.FP.RouterSoftmaxSwap (logitsCode sigmoidCode softmaxCode)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 6200000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


theorem routing_loop (rest : Algebra Ext) (candidate : Bool) (bounds : RegionName → Nat)
    (hindex : 96≤bounds "route_index") (hscore : 96≤bounds "route_score")
    (slot : Nat) (limit : slot≤6) (s : State Ext)
    (ready : RoutingRegisters s (remainingWords candidate slot)) (done : Routed candidate s.mem slot) :
    ∃ t, range (model rest) "slot" slot 6 1 routingCode s=some t ∧
      Safety.rangeSafe (model rest) bounds "slot" slot 6 1 routingCode s ∧
      RoutingRegisters t (remainingWords candidate 6) ∧ Routed candidate t.mem 6 ∧
      (∀ (r : RegionName) i, r ≠ "route_index" → r ≠ "route_score" → t.mem r i = s.mem r i) := by
  by_cases inside : slot<6
  · let step := routeStep rest candidate slot inside s ready
    have next := route_registers rest candidate slot inside s ready
    have more := route_preserved rest candidate slot inside s ready done
    obtain ⟨t,executed,safe,regs,routed,inputs⟩ := routing_loop rest candidate bounds hindex hscore
      (slot+1) (by omega) step.val next more
    refine ⟨t,?_,?_,regs,routed,fun r i hi hs=>(inputs r i hi hs).trans
      (route_frame rest candidate slot inside s ready r i (Or.inl ⟨hi,hs⟩))⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,step.property,bind,Option.bind,executed]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,step.property]
      exact ⟨route_safe rest candidate bounds hindex hscore slot inside s ready,safe⟩
  · have same : slot=6 := by omega
    subst slot
    refine ⟨s,?_,?_,ready,done,fun _ _ _ _=>rfl⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 6-slot
decreasing_by omega

theorem routed_empty (candidate : Bool) (mem : RegionName → Nat → Cell Ext) : Routed candidate mem 0 :=
  ⟨fun _ _ h=>False.elim (Nat.not_lt_zero _ h),fun _ _ h=>False.elim (Nat.not_lt_zero _ h)⟩

theorem run_routing (rest : Algebra Ext) (candidate : Bool) (bounds : RegionName → Nat)
    (hindex : 96≤bounds "route_index") (hscore : 96≤bounds "route_score")
    (s : State Ext) (ready : RoutingRegisters s (remainingWords candidate 0)) :
    ∃ t, run (model rest) [routingStmt] s=some t ∧ Safety.traceSafeList (model rest) bounds [routingStmt] s ∧
      RoutingRegisters t (remainingWords candidate 6) ∧ Routed candidate t.mem 6 ∧
      (∀ (r : RegionName) i, r ≠ "route_index" → r ≠ "route_score" → t.mem r i = s.mem r i) := by
  obtain ⟨t,executed,safe,registers,routed,inputs⟩ := routing_loop rest candidate bounds hindex hscore
    0 (by decide) s ready (routed_empty candidate s.mem)
  refine ⟨t,?_,?_,registers,routed,inputs⟩
  · rw [routing_stmt]
    simp only [run,step,evalOp_unfold,bind,Option.bind,executed]
  · rw [routing_stmt,Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
    · intro _ _
      simp [Safety.traceSafeList]


end
end VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
