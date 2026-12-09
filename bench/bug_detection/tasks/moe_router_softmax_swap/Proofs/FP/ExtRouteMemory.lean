import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtRouteExecution
import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtUniform

namespace VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile.Triton.FP.RouterSoftmaxSwap (logitsCode sigmoidCode softmaxCode)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5700000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


theorem route_writes (rest : Algebra Ext) (candidate : Bool) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords candidate slot)) :
    (routeStep rest candidate slot inside s ready).val.mem=
      (routeScatter (routeScatter s slot "route_index" (Cell.mk .nat slot)) slot "route_score"
        (Cell.mk .real (value32 (uniformScore candidate)))).mem := by
  simp only [routeStep,routeScatter,stripeOffset,FP.SiluExpansion.scatter_memory,State.setReg,State.scatter_regs,
    bop,Broadcast.leftIndex,Broadcast.rightIndex,ofFloat,toFloat,id_eq]

theorem route_index_written (rest : Algebra Ext) (candidate : Bool) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords candidate slot)) (row : Fin 16) :
    (routeStep rest candidate slot inside s ready).val.mem "route_index" (row.val*6+slot)=Cell.mk .nat slot := by
  rw [route_writes,stripe_frame _ _ "route_score" _ _ _ (Or.inl (by decide))]
  exact stripe_write s slot "route_index" _ row

theorem route_score_written (rest : Algebra Ext) (candidate : Bool) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords candidate slot)) (row : Fin 16) :
    (routeStep rest candidate slot inside s ready).val.mem "route_score" (row.val*6+slot)=Cell.mk .real (value32 (uniformScore candidate)) := by
  rw [route_writes]
  exact stripe_write _ slot "route_score" _ row

theorem route_frame (rest : Algebra Ext) (candidate : Bool) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords candidate slot)) (r : RegionName) (i : Nat)
    (unchanged : (r≠"route_index" ∧ r≠"route_score") ∨ ∀ j : TileIndex [16], i≠stripeOffset slot j) :
    (routeStep rest candidate slot inside s ready).val.mem r i=s.mem r i := by
  rw [route_writes]
  rcases unchanged with ⟨hi,hs⟩|offset
  · rw [stripe_frame _ _ _ _ _ _ (Or.inl hs),stripe_frame _ _ _ _ _ _ (Or.inl hi)]
  · rw [stripe_frame _ _ _ _ _ _ (Or.inr offset),stripe_frame _ _ _ _ _ _ (Or.inr offset)]

theorem route_registers (rest : Algebra Ext) (candidate : Bool) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords candidate slot)) :
    RoutingRegisters (routeStep rest candidate slot inside s ready).val (remainingWords candidate (slot+1)) := by
  constructor
  · constructor <;> simp [routeStep,State.setReg,State.scatter_regs,
      ready.axes.tokens,ready.axes.hidden,ready.axes.experts,ready.axes.slots,ready.axes.intermediate]
  · have same : xValues (routeStep rest candidate slot inside s ready).val.mem=xValues s.mem := by
      funext i
      exact congrArg (Cell.read .bf16) (route_frame rest candidate slot inside s ready "x"
        (i.1.val*2048+i.2.1.val) (Or.inl ⟨by decide,by decide⟩))
    have old : (routeStep rest candidate slot inside s ready).val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
      simp [routeStep,State.setReg,State.scatter_regs]
    exact old.trans (ready.x.trans (congrArg some same.symm))
  · simp [routeStep,State.setReg,State.scatter_regs]
    funext i
    rcases i with ⟨row,col,tail⟩
    cases tail
    have minus : (model rest).negInf=value32 inf32 := rfl
    have equal := congrArg value32 (remove_selected candidate slot col)
    simp only [bop,Broadcast.leftIndex,Broadcast.rightIndex,remainingWords,minus,numericEq]
    by_cases now : col.val=slot <;> simpa only [now,decide_true,decide_false,if_true,if_false] using equal

structure Routed (candidate : Bool) (mem : RegionName → Nat → Cell Ext) (slots : Nat) : Prop where
  index : ∀ (i : Fin 16) j, j<slots → mem "route_index" (i.val*6+j)=Cell.mk .nat j
  score : ∀ (i : Fin 16) j, j<slots → mem "route_score" (i.val*6+j)=Cell.mk .real (value32 (uniformScore candidate))

theorem route_preserved (rest : Algebra Ext) (candidate : Bool) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : RoutingRegisters s (remainingWords candidate slot)) (old : Routed candidate s.mem slot) :
    Routed candidate (routeStep rest candidate slot inside s ready).val.mem (slot+1) := by
  have different (i : Fin 16) (j : Nat) (earlier : j<slot) (p : TileIndex [16]) :
      i.val*6+j≠stripeOffset slot p := by unfold stripeOffset; omega
  constructor
  · intro i j processed
    by_cases now : j=slot
    · subst j
      exact route_index_written rest candidate slot inside s ready i
    · have earlier : j<slot := by omega
      rw [route_frame rest candidate slot inside s ready "route_index" _ (Or.inr (different i j earlier))]
      exact old.index i j earlier
  · intro i j processed
    by_cases now : j=slot
    · subst j
      exact route_score_written rest candidate slot inside s ready i
    · have earlier : j<slot := by omega
      rw [route_frame rest candidate slot inside s ready "route_score" _ (Or.inr (different i j earlier))]
      exact old.score i j earlier


end
end VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
