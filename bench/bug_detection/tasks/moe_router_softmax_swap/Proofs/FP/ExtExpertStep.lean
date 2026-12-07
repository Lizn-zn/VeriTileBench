import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtPayload
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertSafety
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.ExtShared
import bench.support.FP.KernelReplay
import bench.support.FP.PortTable
import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtUniform

namespace VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile.Triton.FP.RouterSoftmaxSwap (logitsCode sigmoidCode softmaxCode)
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6800000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


structure DispatchReady (candidate : Bool) (s : State Ext) : Prop where
  shared : SharedReady s
  sample : Payload s.mem
  routed : Routed candidate s.mem 6
  probability : ∀ (i : Fin 16) (j : Fin 6),
    s.mem "route_prob" (i.val*6+j.val)=Cell.mk .bf16 (value16 (uniformWeight candidate))

/-- The value of output cell 0 of a token once expert 0 has contributed. -/
def outWord (candidate : Bool) : Ext := Ext.fin (uniformReal candidate * unit)

def expectedAfter (candidate : Bool) (slot : Nat) : Ext :=
  if slot=0 then zero16 else outWord candidate

open VeriTile.Bench.RoundedExt.Exact in
theorem output_lane (rest : Algebra Ext) (candidate : Bool) (token slot : Nat)
    (s : State Ext) (sample : Payload s.mem)
    (p : s.mem "route_prob" (token*6+slot)=Cell.mk .bf16 (value16 (uniformWeight candidate)))
    (previous : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter candidate slot))) :
    outputAfter (sigmoidRest rest) s.mem token slot slot (0,0,PUnit.unit)=value16 (outWord candidate) := by
  have offset : token*2048+(0:Fin 2048).val=token*2048 := by rw [show (0:Fin 2048).val=0 by rfl,Nat.add_zero]
  unfold outputAfter
  simp only [offset,p,previous,read_word,payload_expert_word rest s.mem sample,uniformWeight,expectedAfter,outWord]
  by_cases h : slot=0
  · simp only [h,if_true,back_mul,back_add,back_cast,zero_add]
  · simp only [h,if_false,back_mul,back_add,back_cast,mul_zero,add_zero]

theorem expert_step (rest : Algebra Ext) (candidate : Bool) (bounds : RegionName → Nat) (valid : Bounds bounds)
    (token slot : Nat) (tokenInside : token<16) (slotInside : slot<6) (s : State Ext)
    (ready : DispatchReady candidate s) (tokenReg : s.regs .nat [] "token"=some (fun _=>token))
    (previous : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter candidate slot))) :
    ∃ t, run (model rest) expertCode (s.setReg "slot" .nat [] (fun _=>slot))=some t ∧
      Safety.traceSafeList (model rest) bounds expertCode (s.setReg "slot" .nat [] (fun _=>slot)) ∧
      DispatchReady candidate t ∧ t.regs .nat [] "token"=some (fun _=>token) ∧
      t.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter candidate (slot+1))) ∧
      ∀ (r : RegionName) i, (r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) → t.mem r i=s.mem r i := by
  inline_lets =>
    let tk : Fin 16 := ⟨token,tokenInside⟩
    let sc : Fin 6 := ⟨slot,slotInside⟩
    let readyInput : Dispatch s token slot := ⟨tokenReg,ready.shared.axes,ready.routed.index tk slot slotInside⟩
    let first := expertLoad (sigmoidRest rest) token slot s readyInput
    let loaded := loaded_registers (sigmoidRest rest) token slot s readyInput
    let mid := activateExperts (sigmoidRest rest) token slot first.val loaded
    let active := activated_registers (sigmoidRest rest) token slot first.val loaded
    let last := finishExpert (sigmoidRest rest) token slot mid.val active
    have same : mid.val.mem=s.mem := (activation_memory (sigmoidRest rest) token slot first.val loaded).trans
      (load_memory (sigmoidRest rest) token slot s readyInput)
    have frame (r : RegionName) (i : Nat) (out : r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) :
        last.val.mem r i=s.mem r i :=
      (finish_frame (sigmoidRest rest) token slot mid.val active r i out).trans (congrFun (congrFun same r) i)
    have sample : Payload mid.val.mem := by rw [same]; exact ready.sample
    have probability : mid.val.mem "route_prob" (token*6+slot)=Cell.mk .bf16 (value16 (uniformWeight candidate)) := by
      rw [same]
      exact ready.probability tk sc
    have old : mid.val.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter candidate slot)) := by
      rw [same]
      exact previous
    have saved := finish_written (sigmoidRest rest) token slot mid.val active (0:Fin 2048)
    simp only [show (0:Fin 2048).val=0 by rfl,Nat.add_zero] at saved
    have result := saved.trans (congrArg (Cell.mk .bf16) (output_lane rest candidate token slot mid.val sample probability old))
    have sameX : last.val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" :=
      (preserve_x_finish (sigmoidRest rest) token slot mid.val active).trans
        ((preserve_x_activate (sigmoidRest rest) token slot first.val loaded).trans (preserve_x_load (sigmoidRest rest) token slot s readyInput))
    have xMemory : xValues last.val.mem=xValues s.mem := by
      funext j
      unfold xValues
      rw [frame "x" _ (Or.inl (by decide))]
    have surviving : DispatchReady candidate last.val := by
      constructor
      · exact ⟨finish_axes (sigmoidRest rest) token slot mid.val active,sameX.trans (ready.shared.input.trans (congrArg some xMemory.symm))⟩
      · exact preserve_payload s.mem last.val.mem ready.sample (fun r i h _ _ _=>frame r i (Or.inl h))
      · constructor
        · intro i j h
          rw [frame "route_index" _ (Or.inl (by decide))]
          exact ready.routed.index i j h
        · intro i j h
          rw [frame "route_score" _ (Or.inl (by decide))]
          exact ready.routed.score i j h
      · intro i j
        rw [frame "route_prob" _ (Or.inl (by decide))]
        exact ready.probability i j
    refine ⟨last.val,?_,?_,surviving,finish_token (sigmoidRest rest) token slot mid.val active,?_,frame⟩
    · rw [expert_split]
      exact append_run _ _ _ _ _ _ first.property (append_run _ _ _ _ _ _ mid.property last.property)
    · rw [expert_split]
      refine append_safe _ _ _ _ _ _ first.property (expert_load_safe (sigmoidRest rest) token slot tokenInside slotInside bounds
        valid.index valid.probability valid.token valid.gate valid.up s readyInput) ?_
      exact append_safe _ _ _ _ _ _ mid.property (expert_activation_safe (sigmoidRest rest) token slot bounds first.val loaded)
        (expert_finish_safe (sigmoidRest rest) token slot tokenInside slotInside bounds valid.down valid.output mid.val active)
    · have nonzero : slot+1≠0 := Nat.succ_ne_zero slot
      simpa only [expectedAfter,nonzero,if_false] using result


end
end VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
