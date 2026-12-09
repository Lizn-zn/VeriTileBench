import bench.bug_detection.tasks.moe_capacity_drop.Proofs.FP.ExtStore
import bench.support.FP.KernelReplay
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtSourceGraph

namespace VeriTile.Triton.FP.MoECapacityDrop.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt (weightAt previousTile)
noncomputable section
set_option maxRecDepth 24500
set_option maxHeartbeats 9300000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def expected (token slot : Nat) : Ext :=
  if token=0 then expectedAfter Bool.false slot else zero16

theorem capacity_output (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (sample : SampleMemory s.mem)
    (weight : s.mem "route_prob" (token*6+slot)=Cell.mk .bf16 (value16 (weight16 Bool.false)))
    (old : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expected token slot))) :
    keptOutput (profile rest) s token (decide (token=0)) (expertValue rest s.mem token slot) (weightAt s token slot)
      (0,0,PUnit.unit)=value16 (expected token (slot+1)) := by
  by_cases first : token=0
  · have before : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter Bool.false slot)) := by
      simpa only [expected,if_pos first] using old
    have word := output_lane rest Bool.false token slot s sample weight before
    have same : keptOutput (profile rest) s token (decide (token=0)) (expertValue rest s.mem token slot)
        (weightAt s token slot) (0,0,PUnit.unit)=outputAfter rest s.mem token slot slot (0,0,PUnit.unit) := by
      simp [keptOutput,first] <;> rfl
    rw [same,word]
    simp [expected,first,expectedAfter,Nat.succ_ne_zero]
  · have offset : token*2048+(0 : Fin 2048).val=token*2048 := by
      rw [show (0:Fin 2048).val=0 by rfl,Nat.add_zero]
    simp only [keptOutput,first,decide_false,Bool.false_eq_true,if_false,previousTile,
      MoETopKRenorm.OnExt.expertOffset,offset,old,read_word,expected]

attribute [local irreducible] storeState VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt.writeRow in
theorem finish_expert (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b)
    (token slot : Nat) (tokenInside : token<16) (slotInside : slot<6) (s : State Ext)
    (ready : ExpertActivated rest s token slot) (flagged : s.regs .bool [] "active"=some (fun _=>decide (token=0))) :
    ∃ t, run (profile rest) (MoETopKRenorm.OnExt.expertDownCode++storeCode) s=some t ∧
      Safety.traceSafeList (profile rest) b (MoETopKRenorm.OnExt.expertDownCode++storeCode) s ∧
      Axes t ∧ t.regs .nat [] "token"=some (fun _=>token) ∧
      t.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" ∧
      t.mem "out" (token*2048)=Cell.mk .bf16 (keptOutput (profile rest) s token (decide (token=0))
        (expertValue rest s.mem token slot) (weightAt s token slot) (0,0,PUnit.unit)) ∧
      ∀ (r : RegionName) i, (r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) → t.mem r i=s.mem r i := by
  inline_lets =>
    let M := profile rest
    let flag := decide (token=0)
    let down := projectDown rest token slot s ready
    let delta := expertValue rest s.mem token slot
    let w := weightAt s token slot
    let last := storeState M down.val token flag delta w
    have memDown : down.val.mem=s.mem := rfl
    have downReg (dtype : TileDType) (shape : TileShape) (n : RegName) (hwd : n≠"wd") (hy : n≠"y") :
        down.val.regs dtype shape n=s.regs dtype shape n := by
      simp [down,projectDown,State.setReg,hwd,hy]
    have hiddenReg : down.val.regs .nat [2048] "h"=some (fun i=>i.1.val) :=
      (downReg _ _ _ (by decide) (by decide)).trans ready.axes.hidden
    have row : down.val.regs .nat [] "token"=some (fun _=>token) :=
      (downReg _ _ _ (by decide) (by decide)).trans ready.tokenIndex
    have weight : down.val.regs .bf16 [] "weight"=some (fun _=>w) :=
      (downReg _ _ _ (by decide) (by decide)).trans ready.routingWeight
    have reduced : down.val.regs .bf16 [1,2048] "y"=some delta :=
      projected_register rest token slot s ready
    have activeFlag : down.val.regs .bool [] "active"=some (fun _=>flag) :=
      (downReg _ _ _ (by decide) (by decide)).trans flagged
    have frame (r : RegionName) (i : Nat) (outside : r≠"out" ∨ ∀ c : Fin 2048, i≠token*2048+c.val) :
        last.mem r i=s.mem r i :=
      (write_frame M down.val token flag delta w r i outside).trans (congrFun (congrFun memDown r) i)
    have lastReg (dtype : TileDType) (shape : TileShape) (n : RegName)
        (hwd : n≠"wd") (hy : n≠"y") (hout : n≠"out") :
        last.regs dtype shape n=s.regs dtype shape n :=
      (write_regs M down.val token flag delta w dtype shape n hout hy).trans (downReg dtype shape n hwd hy)
    have axes : Axes last :=
      ⟨(lastReg _ _ _ (by decide) (by decide) (by decide)).trans ready.axes.tokens,
       (lastReg _ _ _ (by decide) (by decide) (by decide)).trans ready.axes.hidden,
       (lastReg _ _ _ (by decide) (by decide) (by decide)).trans ready.axes.experts,
       (lastReg _ _ _ (by decide) (by decide) (by decide)).trans ready.axes.slots,
       (lastReg _ _ _ (by decide) (by decide) (by decide)).trans ready.axes.intermediate⟩
    have written := write_result M down.val token flag delta w (0:Fin 2048)
    have data : keptOutput M down.val token flag delta w (0,0,PUnit.unit)=
        keptOutput M s token flag delta w (0,0,PUnit.unit) := by
      unfold keptOutput previousTile
      rw [memDown]
    have cell := written.trans (congrArg (Cell.mk .bf16) data)
    refine ⟨last,?_,?_,axes,(lastReg _ _ _ (by decide) (by decide) (by decide)).trans ready.tokenIndex,
      lastReg _ _ _ (by decide) (by decide) (by decide),?_,frame⟩
    · exact append_run _ _ _ _ _ _ down.property
        (write_run M down.val token flag delta w hiddenReg row activeFlag weight reduced)
    · have completeSafety := expert_finish_safe rest token slot tokenInside slotInside b valid.down valid.output s ready
      rw [finish_split, Safety.traceSafeList_append] at completeSafety
      exact append_safe _ _ _ _ _ _ down.property completeSafety.1
        (write_safe M down.val token tokenInside b valid.output flag delta w hiddenReg row activeFlag weight reduced)
    · simpa only [show (0:Fin 2048).val=0 by rfl,Nat.add_zero] using cell

theorem expert_step (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b)
    (token slot : Nat) (tokenInside : token<16) (slotInside : slot<6) (s : State Ext)
    (ready : DispatchReady Bool.false s) (tokenReg : s.regs .nat [] "token"=some (fun _=>token))
    (old : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expected token slot))) :
    ∃ t, run (profile rest) slots (s.setReg "slot" .nat [] (fun _=>slot))=some t ∧
      Safety.traceSafeList (profile rest) b slots (s.setReg "slot" .nat [] (fun _=>slot)) ∧
      DispatchReady Bool.false t ∧ t.regs .nat [] "token"=some (fun _=>token) ∧
      t.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expected token (slot+1))) ∧
      ∀ (r : RegionName) i, (r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) → t.mem r i=s.mem r i := by
  inline_lets =>
    let M := profile rest
    let input : Dispatch s token slot :=
      ⟨tokenReg,ready.shared.axes,ready.routed.index ⟨token,tokenInside⟩ slot slotInside⟩
    obtain ⟨first,doneFirst,safeFirst,memFirst,loaded,flagFirst,xFirst⟩ :=
      prepared M b valid s token slot tokenInside slotInside ready.routed input
    let mid := activateExperts rest token slot first loaded
    let active := activated_registers rest token slot first loaded
    have memMid : mid.val.mem=s.mem := (activation_memory rest token slot first loaded).trans memFirst
    have flag : mid.val.regs .bool [] "active"=some (fun _=>decide (token=0)) := by
      simp [mid,activateExperts,expertDots,expertPointwise,State.setReg,flagFirst]
    obtain ⟨last,doneLast,safeLast,axes,index,inputReg,written,kept⟩ :=
      finish_expert rest b valid token slot tokenInside slotInside mid.val active flag
    have frame (r : RegionName) (i : Nat) (outside : r≠"out" ∨ ∀ c : Fin 2048, i≠token*2048+c.val) :
        last.mem r i=s.mem r i :=
      (kept r i outside).trans (congrFun (congrFun memMid r) i)
    have prev : mid.val.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expected token slot)) := by
      rw [memMid]
      exact old
    have sample : SampleMemory mid.val.mem := by rw [memMid]; exact ready.sample
    have probability : mid.val.mem "route_prob" (token*6+slot)=Cell.mk .bf16 (value16 (weight16 Bool.false)) := by
      rw [memMid]
      exact ready.probability ⟨token,tokenInside⟩ ⟨slot,slotInside⟩
    have result := written.trans (congrArg (Cell.mk .bf16)
      (capacity_output rest token slot mid.val sample probability prev))
    have stableX : mid.val.regs .bf16 [16,2048] "x"=first.regs .bf16 [16,2048] "x" := by
      simp [mid,activateExperts,expertDots,expertPointwise,State.setReg]
    have xMem : xValues last.mem=xValues s.mem := by
      funext i
      exact congrArg (Cell.read .bf16) (frame "x" (i.1.val*2048+i.2.1.val) (Or.inl (by decide)))
    have invariant : DispatchReady Bool.false last := by
      constructor
      · exact ⟨axes,inputReg.trans (stableX.trans (xFirst.trans (ready.shared.input.trans (congrArg some xMem.symm))))⟩
      · exact preserve_sample s.mem last.mem ready.sample (fun r i out _ _ _=>frame r i (Or.inl out))
      · constructor
        · intro i j h
          exact (frame "route_index" _ (Or.inl (by decide))).trans (ready.routed.index i j h)
        · intro i j h
          exact (frame "route_score" _ (Or.inl (by decide))).trans (ready.routed.score i j h)
      · intro i j
        exact (frame "route_prob" _ (Or.inl (by decide))).trans (ready.probability i j)
    have split :
        slots=preparation++(MoETopKRenorm.OnExt.expertActivationCode++(MoETopKRenorm.OnExt.expertDownCode++storeCode)) := by
      rw [slot_code,common_activation,common_down]
      simp only [preparation,List.append_assoc]
      rfl
    refine ⟨last,?_,?_,invariant,index,result,frame⟩
    · rw [split]
      exact append_run _ _ _ _ _ _ doneFirst (append_run _ _ _ _ _ _ mid.property doneLast)
    · rw [split]
      refine append_safe _ _ _ _ _ _ doneFirst safeFirst ?_
      exact append_safe _ _ _ _ _ _ mid.property (expert_activation_safe rest token slot b first loaded) safeLast


end
end VeriTile.Triton.FP.MoECapacityDrop.OnExt
