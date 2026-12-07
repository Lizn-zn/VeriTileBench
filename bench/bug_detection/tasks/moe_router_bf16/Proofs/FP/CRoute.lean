import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.CScore

/-! The candidate's routing loop: the scores stay in bf16 registers and are
widened only for the selection. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN.Cand
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt
open VeriTile.Bench.RoundedExt.Single (back f8 f24 N)
open VeriTile.Bench.Nearest
open VeriTile.Triton.FP.MoERouterBF16 (candidateCode scoringCode routeStmt routeCode weightsCode)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 5700000
set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedVariables false

theorem widened (rest : Algebra Ext) (slot : Nat) :
    (fun i => ofFloat .real ((profile rest).cast p32 .bf16 .real (toFloat .bf16 (remaining slot i)))) = remainingWords slot := by
  funext i
  show back.cast p32 .bf16 .real (routeWord slot i.2.1) = routeWord slot i.2.1
  unfold routeWord
  split_ifs
  · exact VeriTile.Bench.RoundedExt.Single.back_cast_negInf _ _ _
  · exact VeriTile.Bench.RoundedExt.Single.back_widen _ _

def routeStep (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : Registers s (remaining slot)) :
    {t : State Ext // run (profile rest) routeCode (s.setReg "slot" .nat [] (fun _=>slot))=some t} := by
  refine ⟨?_,?_⟩
  swap
  simp [routeCode,routeStmt,emptyLoop,candidateCode,VeriTile.Bench.BugDetection.moe_router_bf16.Kernels.candidate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,natLt,natLe,numericEq,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.axes.tokens,ready.axes.experts,ready.lanes,widened rest slot,
    exact_indexed rest (some .fp32) slot inside,exact_maximum rest (some .fp32) slot inside]
  erw [exact_indexed rest (some .fp32) slot inside]
  simp [Option.map,State.setReg,ready.lanes,ready.axes.tokens,ready.axes.experts,widened rest slot,
    exact_maximum rest (some .fp32) slot inside,store,State.scatter_regs,bop,Broadcast.leftIndex,Broadcast.rightIndex]
  erw [exact_maximum rest (some .fp32) slot inside]

theorem route_safe (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hi : 96≤bounds "route_index") (hp : 96≤bounds "route_score") (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : Registers s (remaining slot)) :
    Safety.traceSafeList (profile rest) bounds routeCode (s.setReg "slot" .nat [] (fun _=>slot)) := by
  simp [routeCode,routeStmt,emptyLoop,candidateCode,VeriTile.Bench.BugDetection.moe_router_bf16.Kernels.candidate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp,Safety.safeAddress,
    Safety.safeMask,Safety.addressSafe,Safety.maskActive,step,run,evalExpr,evalComputeOp,evalOp_unfold,
    State.setReg,numeric,numericEq,numericLt,numericLe,natLt,natLe,bop,store,Region.cast,ComputeDType.eraseDType,
    Broadcast.leftIndex,Broadcast.rightIndex,Option.bind,State.scatter_regs,TileShape.axisDim,
    ready.axes.tokens,ready.axes.experts,ready.lanes,widened rest slot,
    exact_indexed rest (some .fp32) slot inside,exact_maximum rest (some .fp32) slot inside]
  all_goals try erw [exact_indexed rest (some .fp32) slot inside]
  all_goals try simp [Option.map,State.setReg,ready.lanes,ready.axes.tokens,ready.axes.experts,widened rest slot,
    exact_maximum rest (some .fp32) slot inside,store,State.scatter_regs,bop,Broadcast.leftIndex,Broadcast.rightIndex,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,numeric,natLt,natLe,numericEq]
  all_goals try simp only [Safety.safeOp.eq_def]
  all_goals repeat' apply And.intro
  all_goals first
    | exact True.intro
    | (intro i; have bound := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hi)
    | (intro i; have bound := i.isLt; exact Nat.lt_of_lt_of_le (by omega) hp)

/-- The selected score as the candidate stores it. -/
def topWord (rest : Algebra Ext) : Ext := (profile rest).cast none .real .bf16 (value32 half32)

theorem top_word (rest : Algebra Ext) : topWord rest = Ext.fin (1 / 2) :=
  (VeriTile.Bench.RoundedExt.Single.back_cast16 _ _).trans half8

theorem route_writes (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : Registers s (remaining slot)) :
    (routeStep rest slot inside s ready).val.mem=
      (routeScatter (routeScatter s slot "route_index" (Cell.mk .nat slot)) slot "route_score"
        (Cell.mk .bf16 (topWord rest))).mem := by
  simp only [routeStep,routeScatter,stripeOffset,FP.SiluExpansion.scatter_memory,State.setReg,State.scatter_regs,
    bop,Broadcast.leftIndex,Broadcast.rightIndex,ofFloat,toFloat,id_eq,topWord]

theorem route_index_written (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : Registers s (remaining slot)) (row : Fin 16) :
    (routeStep rest slot inside s ready).val.mem "route_index" (row.val*6+slot)=Cell.mk .nat slot := by
  rw [route_writes,stripe_frame _ _ "route_score" _ _ _ (Or.inl (by decide))]
  exact stripe_write s slot "route_index" _ row

theorem route_score_written (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : Registers s (remaining slot)) (row : Fin 16) :
    (routeStep rest slot inside s ready).val.mem "route_score" (row.val*6+slot)=Cell.mk .bf16 (Ext.fin (1 / 2)) := by
  rw [route_writes, top_word]
  exact stripe_write _ slot "route_score" _ row

theorem route_frame (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : Registers s (remaining slot)) (r : RegionName) (i : Nat)
    (unchanged : (r≠"route_index" ∧ r≠"route_score") ∨ ∀ j : TileIndex [16], i≠stripeOffset slot j) :
    (routeStep rest slot inside s ready).val.mem r i=s.mem r i := by
  rw [route_writes]
  rcases unchanged with ⟨hi,hs⟩|offset
  · rw [stripe_frame _ _ _ _ _ _ (Or.inl hs),stripe_frame _ _ _ _ _ _ (Or.inl hi)]
  · rw [stripe_frame _ _ _ _ _ _ (Or.inr offset),stripe_frame _ _ _ _ _ _ (Or.inr offset)]

theorem route_registers (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : Registers s (remaining slot)) :
    Registers (routeStep rest slot inside s ready).val (remaining (slot+1)) := by
  constructor
  · constructor <;> simp [routeStep,State.setReg,State.scatter_regs,
      ready.axes.tokens,ready.axes.hidden,ready.axes.experts,ready.axes.slots,ready.axes.intermediate]
  · have same : xValues (routeStep rest slot inside s ready).val.mem=xValues s.mem := by
      funext i
      exact congrArg (Cell.read .bf16) (route_frame rest slot inside s ready "x"
        (i.1.val*2048+i.2.1.val) (Or.inl ⟨by decide,by decide⟩))
    have old : (routeStep rest slot inside s ready).val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
      simp [routeStep,State.setReg,State.scatter_regs]
    exact old.trans (ready.x.trans (congrArg some same.symm))
  · simp [routeStep,State.setReg,State.scatter_regs]
    funext i
    rcases i with ⟨row,col,tail⟩
    cases tail
    have minus : (profile rest).cast p32 .real .bf16 (profile rest).negInf=inf32 :=
      VeriTile.Bench.RoundedExt.Single.back_cast_negInf _ _ _
    have equal := remove_selected slot col
    simp only [bop,Broadcast.leftIndex,Broadcast.rightIndex,remaining,minus,numericEq,ofFloat,toFloat,id_eq]
    by_cases now : col.val=slot <;> simpa only [now,decide_true,decide_false,if_true,if_false] using equal

/-- The slots selected so far, with the scores in the candidate's bf16 cells. -/
structure Routed (mem : RegionName → Nat → Cell Ext) (slots : Nat) : Prop where
  index : ∀ (i : Fin 16) j, j<slots → mem "route_index" (i.val*6+j)=Cell.mk .nat j
  score : ∀ (i : Fin 16) j, j<slots → mem "route_score" (i.val*6+j)=Cell.mk .bf16 (Ext.fin (1 / 2))

theorem route_preserved (rest : Algebra Ext) (slot : Nat) (inside : slot<6)
    (s : State Ext) (ready : Registers s (remaining slot)) (old : Routed s.mem slot) :
    Routed (routeStep rest slot inside s ready).val.mem (slot+1) := by
  have different (i : Fin 16) (j : Nat) (earlier : j<slot) (p : TileIndex [16]) :
      i.val*6+j≠stripeOffset slot p := by unfold stripeOffset; omega
  constructor
  · intro i j processed
    by_cases now : j=slot
    · subst j
      exact route_index_written rest slot inside s ready i
    · have earlier : j<slot := by omega
      rw [route_frame rest slot inside s ready "route_index" _ (Or.inr (different i j earlier))]
      exact old.index i j earlier
  · intro i j processed
    by_cases now : j=slot
    · subst j
      exact route_score_written rest slot inside s ready i
    · have earlier : j<slot := by omega
      rw [route_frame rest slot inside s ready "route_score" _ (Or.inr (different i j earlier))]
      exact old.score i j earlier

theorem routing_loop (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hindex : 96≤bounds "route_index") (hscore : 96≤bounds "route_score")
    (slot : Nat) (limit : slot≤6) (s : State Ext)
    (ready : Registers s (remaining slot)) (done : Routed s.mem slot) (sample : SampleMemory s.mem) :
    ∃ t, range (profile rest) "slot" slot 6 1 routeCode s=some t ∧
      Safety.rangeSafe (profile rest) bounds "slot" slot 6 1 routeCode s ∧
      Registers t (remaining 6) ∧ Routed t.mem 6 ∧ SampleMemory t.mem := by
  by_cases inside : slot<6
  · let step := routeStep rest slot inside s ready
    have next := route_registers rest slot inside s ready
    have more := route_preserved rest slot inside s ready done
    have source : SampleMemory step.val.mem := preserve_sample s.mem step.val.mem sample (fun r i _ hi hs _ =>
        route_frame rest slot inside s ready r i (Or.inl ⟨hi,hs⟩))
    obtain ⟨t,executed,safe,regs,routed,inputs⟩ := routing_loop rest bounds hindex hscore
      (slot+1) (by omega) step.val next more source
    refine ⟨t,?_,?_,regs,routed,inputs⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,step.property,bind,Option.bind,executed]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,step.property]
      exact ⟨route_safe rest bounds hindex hscore slot inside s ready,safe⟩
  · have same : slot=6 := by omega
    subst slot
    refine ⟨s,?_,?_,ready,done,sample⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 6-slot
decreasing_by omega

theorem run_routing (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hindex : 96≤bounds "route_index") (hscore : 96≤bounds "route_score")
    (s : State Ext) (ready : Registers s (remaining 0)) (sample : SampleMemory s.mem) :
    ∃ t, run (profile rest) [routeStmt] s=some t ∧ Safety.traceSafeList (profile rest) bounds [routeStmt] s ∧
      Registers t (remaining 6) ∧ Routed t.mem 6 ∧ SampleMemory t.mem := by
  obtain ⟨t,executed,safe,registers,routed,inputs⟩ := routing_loop rest bounds hindex hscore
    0 (by decide) s ready ⟨fun _ _ h=>False.elim (Nat.not_lt_zero _ h),fun _ _ h=>False.elim (Nat.not_lt_zero _ h)⟩ sample
  refine ⟨t,?_,?_,registers,routed,inputs⟩
  · rw [MoERouterBF16.route_stmt]
    simp only [run,step,evalOp_unfold,bind,Option.bind,executed]
  · rw [MoERouterBF16.route_stmt,Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
    · intro _ _
      simp [Safety.traceSafeList]

end
end VeriTile.Triton.FP.MoETopKRenorm.OnN.Cand
