import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtSeed
import bench.bug_detection.tasks.moe_router_softmax_swap.Proofs.FP.ExtExpertLoops
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSharedOutput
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
set_option maxRecDepth 24500
set_option maxHeartbeats 12500000
set_option linter.unusedVariables false


def kernel (candidate : Bool) : ComputeKernel :=
  if candidate then VeriTile.Bench.BugDetection.moe_router_softmax_swap.Kernels.candidate
  else VeriTile.Bench.BugDetection.moe_router_softmax_swap.Kernels.original

theorem after_probability (rest : Algebra Ext) (candidate : Bool) (s t : State Ext)
    (ready : RoutingRegisters s (remainingWords candidate 6)) (sample : Payload s.mem)
    (routed : Routed candidate s.mem 6) (seeding : SeedFacts (model rest) s t) :
    DispatchReady candidate t := by
  have frame := seeding.frame
  have memoryX : xValues t.mem=xValues s.mem := by
    funext i
    unfold xValues
    exact congrArg (Cell.read .bf16) (frame "x" _ (by decide) (by decide))
  constructor
  · exact ⟨seeding.axes,seeding.input.trans (ready.x.trans (congrArg some memoryX.symm))⟩
  · exact preserve_payload s.mem t.mem sample (fun r i out _ _ prob=>frame r i out prob)
  · constructor
    · intro i j h
      exact (frame "route_index" _ (by decide) (by decide)).trans (routed.index i j h)
    · intro i j h
      exact (frame "route_score" _ (by decide) (by decide)).trans (routed.score i j h)
  · intro i j
    exact (seeding.weights i j).trans
      (congrArg (Cell.mk .bf16) (probability_word rest candidate s routed (i,j,PUnit.unit)))

open VeriTile.Bench.RoundedExt.Exact in
theorem shared_preserves (rest : Algebra Ext) (candidate : Bool) (s : State Ext)
    (ready : SharedReady s) (sample : Payload s.mem)
    (value : s.mem "out" 0=Cell.mk .bf16 (value16 (outWord candidate))) :
    (sharedStage (sigmoidRest rest) s ready).val.mem "out" 0=Cell.mk .bf16 (value16 (outWord candidate)) := by
  rw [shared_read]
  unfold sharedValue
  have loc : (0 : Fin 16).val*2048+(0 : Fin 2048).val=0 := rfl
  simp only [loc,value,read_word,payload_shared_zero rest s.mem sample,outWord,back_add,back_cast,add_zero]

attribute [local irreducible] sharedStage in
theorem run_source (rest : Algebra Ext) (candidate : Bool) (bounds : RegionName → Nat)
    (valid : Bounds bounds) (s : State Ext) (sample : Payload s.mem)
    (router : ∀ i, s.mem "router" i=Cell.mk .real (value32 (routerWord i))) :
    ∃ t, run (model rest) (kernel candidate).surfaceBody s=some t ∧
      Safety.traceSafeList (model rest) bounds (kernel candidate).surfaceBody s ∧
      t.mem "out" 0=Cell.mk .bf16 (value16 (outWord candidate)) := by
  inline_lets =>
    let first := setupStage (model rest) s
    have axes := setup_axes (model rest) s
    let logits := logitStage rest first.val axes
    have ready := logit_registers rest first.val axes
    have logitsMem : logits.val.mem=s.mem := (logit_memory rest first.val axes).trans (setup_memory (model rest) s)
    have originalX (i : Nat) : s.mem "x" i=Cell.mk .bf16 (value16 (xWord i)) := sample.token i
    have witnesses : logitValues rest logits.val.mem=uniformLogits := by
      rw [logitsMem]
      exact exact_logit rest s.mem originalX router
    have logitsRegister : logits.val.regs .real [16,128] "logits" = some uniformLogits :=
      ready.logit.trans (congrArg some witnesses)
    let selected := selectedState rest candidate logits.val logitsRegister
    have selectedMem : selected.val.mem=s.mem := (selected_memory rest candidate logits.val logitsRegister).trans logitsMem
    have selectedRegs : RoutingRegisters selected.val (remainingWords candidate 0) := by
      simpa only [remainingWords,routeWord,Nat.not_lt_zero,if_false] using
        selected_registers rest candidate logits.val ready logitsRegister
    obtain ⟨chosen,chooseRun,chooseSafe,chooseRegs,chosenScores,chooseFrame⟩ :=
      run_routing rest candidate bounds valid.index valid.score selected.val selectedRegs
    have chosenSample : Payload chosen.mem :=
      preserve_payload s.mem chosen.mem sample (fun r i _ hi hs _=>
        (chooseFrame r i hi hs).trans (congrFun (congrFun selectedMem r) i))
    obtain ⟨seeded,seedRun,seedSafe,seeding⟩ :=
      seed_result (model rest) bounds chosen chooseRegs.axes valid.score valid.probability valid.output
    have dispatch := after_probability rest candidate chosen seeded chooseRegs chosenSample chosenScores seeding
    have clear : ∀ j : Fin 16, cleared seeded.mem j := by
      intro j col
      exact (seeding.output j col).trans
        (congrArg (Cell.mk .bf16) (zero_tile (sigmoidRest rest) (j,col,PUnit.unit)))
    obtain ⟨experts,expertRun,expertSafe,expertRegs,expertWord⟩ :=
      run_experts rest candidate bounds valid seeded dispatch clear
    unfold holdsWord at expertWord
    rw [Nat.zero_mul] at expertWord
    let shared := sharedStage (sigmoidRest rest) experts expertRegs.shared
    refine ⟨shared.val,?_,?_,?_⟩
    · rw [kernel,actual_sections]
      exact append_run _ _ _ _ _ _ first.property
        (append_run _ _ _ _ _ _ logits.property
          (append_run _ _ _ _ _ _ selected.property
            (append_run _ _ _ _ _ _ chooseRun
              (append_run _ _ _ _ _ _ seedRun
                (append_run _ _ _ _ _ _ expertRun shared.property)))))
    · rw [kernel,actual_sections]
      refine append_safe _ _ _ _ _ _ first.property (setup_safe (model rest) bounds s) ?_
      refine append_safe _ _ _ _ _ _ logits.property (logit_safe rest bounds valid.token valid.router first.val axes) ?_
      refine append_safe _ _ _ _ _ _ selected.property (selected_safe rest candidate bounds logits.val logitsRegister) ?_
      refine append_safe _ _ _ _ _ _ chooseRun chooseSafe ?_
      refine append_safe _ _ _ _ _ _ seedRun seedSafe ?_
      exact append_safe _ _ _ _ _ _ expertRun expertSafe
        (shared_safe (sigmoidRest rest) bounds experts expertRegs.shared valid.sharedGate valid.sharedUp valid.sharedDown valid.output)
    · exact shared_preserves rest candidate experts expertRegs.shared expertRegs.sample expertWord


end
end VeriTile.Triton.FP.RouterSoftmaxSwap.OnExt
