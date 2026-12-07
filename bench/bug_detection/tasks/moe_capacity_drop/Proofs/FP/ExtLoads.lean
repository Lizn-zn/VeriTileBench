import bench.bug_detection.tasks.moe_capacity_drop.Proofs.FP.ExtFlag
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtLoads
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtSourceGraph

namespace VeriTile.Triton.FP.MoECapacityDrop.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Bench.BugDetection.moe_capacity_drop
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt (weightAt projectedInputs weights_run weights_safe)
noncomputable section
set_option maxRecDepth 20500
set_option maxHeartbeats 7800000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def picked (s : State Ext) (token slot : Nat) : State Ext :=
  let loop := s.setReg "slot" .nat [] (fun _=>slot)
  let expert := loop.setReg "expert" .nat [] (fun _=>slot)
  let weighted := expert.setReg "weight" .bf16 [] (fun _=>weightAt s token slot)
  weighted.setReg "xin" .bf16 [1,2048] (tokenInput s.mem token)

theorem pick_run (M : Algebra Ext) (s : State Ext) (token slot : Nat) (ready : Dispatch s token slot) :
    run M pickCode (s.setReg "slot" .nat [] (fun _=>slot))=some (picked s token slot) := by
  simp [pickCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,
    Broadcast.leftIndex,Broadcast.rightIndex,ComputeDType.eraseDType,TileShape.axisDim,
    ready.tokenIndex,ready.axes.hidden,ready.index,read_word,picked,weightAt,tokenInput] <;> rfl

theorem pick_safe (M : Algebra Ext) (s : State Ext) (token slot : Nat) (ready : Dispatch s token slot)
    (tokenInside : token<16) (slotInside : slot<6) (b : RegionName → Nat)
    (hi : 96≤b "route_index") (hp : 96≤b "route_prob") (hx : 32768≤b "x") :
    Safety.traceSafeList M b pickCode (s.setReg "slot" .nat [] (fun _=>slot)) := by
  simp [pickCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,ComputeKernel.surfaceBody,
    Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,
    ComputeDType.eraseDType,TileShape.axisDim,ready.tokenIndex,ready.axes.hidden,ready.index,read_word]
  repeat' apply And.intro
  all_goals first
    | exact True.intro
    | exact Nat.lt_of_lt_of_le (by omega) hi
    | exact Nat.lt_of_lt_of_le (by omega) hp
    | (intro i; have a:=i.isLt; exact Nat.lt_of_lt_of_le (by omega) hx)
    | (intro i j; have a:=i.isLt; have z:=j.isLt; exact Nat.lt_of_lt_of_le (by omega) hx)

theorem moved_weight_code : weightLoads=MoEProbabilitiesOnInput.projectionInputCode := rfl

def preparation := pickCode++(counterCode++weightLoads)

theorem prepared (M : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b)
    (s : State Ext) (token slot : Nat) (tokenInside : token<16) (slotInside : slot<6)
    (routed : Routed s.mem 6) (ready : Dispatch s token slot) :
    ∃ t, run M preparation (s.setReg "slot" .nat [] (fun _=>slot))=some t ∧
      Safety.traceSafeList M b preparation (s.setReg "slot" .nat [] (fun _=>slot)) ∧ t.mem=s.mem ∧
      ExpertInputs t token slot ∧
      t.regs .bool [] "active"=some (fun _=>decide (token=0)) ∧
      t.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
  let first := picked s token slot
  have tokenReg : first.regs .nat [] "token"=some (fun _=>token) := by
    simp [first,picked,State.setReg,ready.tokenIndex]
  have slotReg : first.regs .nat [] "slot"=some (fun _=>slot) := rfl
  have expertReg : first.regs .nat [] "expert"=some (fun _=>slot) := rfl
  obtain ⟨mid,registered,safe,same,active,frame⟩ := counter_stage M b valid.index first token slot
    tokenInside slotInside routed tokenReg slotReg expertReg
  have ax : Axes mid := by
    constructor
    · rw [frame _ _ "t" (by decide) (by decide) (by decide) (by decide)]
      simpa [first,picked,State.setReg] using ready.axes.tokens
    · rw [frame _ _ "h" (by decide) (by decide) (by decide) (by decide)]
      simpa [first,picked,State.setReg] using ready.axes.hidden
    · rw [frame _ _ "e" (by decide) (by decide) (by decide) (by decide)]
      simpa [first,picked,State.setReg] using ready.axes.experts
    · rw [frame _ _ "j" (by decide) (by decide) (by decide) (by decide)]
      simpa [first,picked,State.setReg] using ready.axes.slots
    · rw [frame _ _ "k" (by decide) (by decide) (by decide) (by decide)]
      simpa [first,picked,State.setReg] using ready.axes.intermediate
  have chosen : mid.regs .nat [] "expert"=some (fun _=>slot) :=
    (frame _ _ "expert" (by decide) (by decide) (by decide) (by decide)).trans expertReg
  have current : mid.regs .nat [] "token"=some (fun _=>token) :=
    (frame _ _ "token" (by decide) (by decide) (by decide) (by decide)).trans tokenReg
  have lane : mid.regs .nat [] "slot"=some (fun _=>slot) :=
    (frame _ _ "slot" (by decide) (by decide) (by decide) (by decide)).trans slotReg
  let finish := projectedInputs mid slot
  have finishMem : finish.mem=s.mem := same
  have expertInputs : ExpertInputs finish token slot := by
    constructor
    · constructor <;> simp [finish,projectedInputs,State.setReg,ax.tokens,ax.hidden,ax.experts,ax.slots,ax.intermediate]
    · simp [finish,projectedInputs,State.setReg,current]
    · simp [finish,projectedInputs,State.setReg,lane]
    · simp [finish,projectedInputs,State.setReg,chosen]
    · have read := frame .bf16 [] "weight" (by decide) (by decide) (by decide) (by decide)
      simp [finish,projectedInputs,State.setReg,read,same,first,picked,weightAt]
    · have read := frame .bf16 [1,2048] "xin" (by decide) (by decide) (by decide) (by decide)
      simp [finish,projectedInputs,State.setReg,read,same,first,picked]
    · rfl
    · rfl
  refine ⟨finish,?_,?_,finishMem,expertInputs,?_,?_⟩
  · rw [preparation,moved_weight_code]
    exact append_run _ _ _ _ _ _ (pick_run M s token slot ready)
      (append_run _ _ _ _ _ _ registered (weights_run M mid slot ax chosen))
  · rw [preparation,moved_weight_code]
    refine append_safe _ _ _ _ _ _ (pick_run M s token slot ready)
      (pick_safe M s token slot ready tokenInside slotInside b valid.index valid.probability valid.token) ?_
    exact append_safe _ _ _ _ _ _ registered safe (weights_safe M mid slot slotInside ax chosen b valid.gate valid.up)
  · simp [finish,projectedInputs,State.setReg,active]
  · have x := frame .bf16 [16,2048] "x" (by decide) (by decide) (by decide) (by decide)
    simp [finish,projectedInputs,State.setReg,x,first,picked]


end
end VeriTile.Triton.FP.MoECapacityDrop.OnExt
