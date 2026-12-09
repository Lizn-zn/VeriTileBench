import bench.support.FP.Lemmas.MoETopKRenorm.ExpertLoops
import bench.support.FP.Lemmas.MoETopKRenorm.SharedOutput
import bench.support.FP.Lemmas.StableTopK.Trace
import bench.support.FP.KernelReplay
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.Lemmas.MaskFill.SourceGraph
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 7600000
set_option linter.unusedSimpArgs false

attribute [local irreducible] List.finRange TileShape.allIndices

theorem after_probability (rest : Algebra Carrier) (candidate : Bool) (s : State Carrier)
    (ready : RoutingRegisters s (remainingWords 6)) (sample : SampleMemory s.mem) (routed : Routed s.mem 6) :
    DispatchReady candidate (probStage (profile rest) candidate s ready.axes).val := by
  inline_lets =>
    let next := probStage (profile rest) candidate s ready.axes
    have frame (r : RegionName) (i : Nat) (out : r≠"out") (prob : r≠"route_prob") :
        next.val.mem r i=s.mem r i :=
      probability_frame rest candidate s ready.axes r i out prob
    have memoryX : xValues next.val.mem=xValues s.mem := by
      funext i
      exact congrArg (fun c : Cell Carrier => c.read .bf16)
        (frame "x" (i.1.val * 2048 + i.2.1.val) (by decide) (by decide))
    have regX : next.val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
      cases candidate <;> simp [next,probStage,probabilityState,probabilityRegs,matrixScatter,State.setReg,State.scatter_regs]
    constructor
    · exact ⟨probability_axes rest candidate s ready.axes,regX.trans (ready.x.trans (congrArg some memoryX.symm))⟩
    · exact preserve_sample s.mem next.val.mem sample (fun r i out _ _ prob=>frame r i out prob)
    · constructor
      · intro i j h
        rw [frame "route_index" _ (by decide) (by decide)]
        exact routed.index i j h
      · intro i j h
        rw [frame "route_score" _ (by decide) (by decide)]
        exact routed.score i j h
    · exact probability_written rest candidate s ready.axes routed

private def beforeDispatch := setupCode ++ (scoreCode ++ [routingStmt])
private def afterDispatch (candidate : Bool) := probabilityCode candidate ++ ([expertStmt] ++ sharedCode)

private theorem group_code (candidate : Bool) : program candidate = beforeDispatch ++ afterDispatch candidate := by
  exact (program_code candidate).trans
    (by simp only [beforeDispatch, afterDispatch, List.append_assoc])

attribute [local irreducible] setupStage scoreStage in
private theorem run_routing_prefix (rest : Algebra Carrier) (bounds : RegionName → Nat)
    (valid : Bounds bounds) (s : State Carrier) (sample : SampleMemory s.mem) :
    ∃ selected, Trace (profile rest) bounds beforeDispatch s selected ∧
      RoutingRegisters selected (remainingWords 6) ∧ Routed selected.mem 6 ∧ SampleMemory selected.mem := by
  inline_lets =>
    let first := setupStage (profile rest) s
    have firstAxes := setup_axes (profile rest) s
    let scored := scoreStage rest first.val firstAxes
    have same : scored.val.mem=s.mem := (score_memory rest first.val firstAxes).trans (setup_memory (profile rest) s)
    have scoredInputs : SampleMemory scored.val.mem := by rw [same]; exact sample
    have retained : RoutingRegisters scored.val (remainingWords 0) := by
      have regs := score_registers rest first.val firstAxes
      have init : scores rest first.val.mem=remainingWords 0 :=
        initial_words rest first.val.mem (by rw [setup_memory]; exact sample)
      rw [init] at regs
      exact regs
    obtain ⟨selected,selectionRun,selectionSafe,selectionRegs,selectionValues,selectionInputs⟩ :=
      run_routing rest bounds valid.index valid.score scored.val retained scoredInputs
    have setupTrace : Trace (profile rest) bounds setupCode s first.val :=
      ⟨first.property, setup_safe (profile rest) bounds s⟩
    have scoreTrace : Trace (profile rest) bounds scoreCode first.val scored.val :=
      ⟨scored.property, score_safe rest bounds valid.token valid.router first.val firstAxes⟩
    have routeTrace : Trace (profile rest) bounds [routingStmt] scored.val selected :=
      ⟨selectionRun, selectionSafe⟩
    exact ⟨selected, setupTrace.concat (scoreTrace.concat routeTrace), selectionRegs, selectionValues, selectionInputs⟩

#axiomsClean run_routing_prefix

attribute [local irreducible] probStage profile in
private theorem run_probability_stage (rest : Algebra Carrier) (candidate : Bool) (bounds : RegionName → Nat)
    (valid : Bounds bounds) (selected : State Carrier) (selectionRegs : RoutingRegisters selected (remainingWords 6))
    (selectionValues : Routed selected.mem 6) (selectionInputs : SampleMemory selected.mem) :
    ∃ t, Trace (profile rest) bounds (probabilityCode candidate) selected t ∧
      DispatchReady candidate t ∧ ∀ j : Fin 16, cleared t.mem j := by
  inline_lets =>
    let seeded := probStage (profile rest) candidate selected selectionRegs.axes
    have dispatch := after_probability rest candidate selected selectionRegs selectionInputs selectionValues
    have clear : ∀ j : Fin 16, cleared seeded.val.mem j :=
      zero_written rest candidate selected selectionRegs.axes
    have probabilityTrace : Trace (profile rest) bounds (probabilityCode candidate) selected seeded.val :=
      ⟨seeded.property, probability_safe (profile rest) candidate bounds valid.score valid.probability
        valid.output selected selectionRegs.axes⟩
    exact ⟨seeded.val, probabilityTrace, dispatch, clear⟩

#axiomsClean run_probability_stage

attribute [local irreducible] sharedStage in
private theorem run_expert_tail (rest : Algebra Carrier) (candidate : Bool) (bounds : RegionName → Nat)
    (valid : Bounds bounds) (seeded : State Carrier) (dispatch : DispatchReady candidate seeded)
    (clear : ∀ j : Fin 16, cleared seeded.mem j) :
    ∃ t, Trace (profile rest) bounds ([expertStmt] ++ sharedCode) seeded t ∧
      t.mem "out" 0 = Cell.mk .bf16 (value16 (weight16 candidate)) := by
  inline_lets =>
    obtain ⟨experts,expertRun,expertSafe,expertRegs,expertWord⟩ :=
      run_experts rest candidate bounds valid seeded dispatch clear
    let shared := sharedStage rest experts expertRegs.shared
    have final := shared_preserves rest candidate experts expertRegs.shared expertRegs.sample expertWord
    have expertTrace : Trace (profile rest) bounds [expertStmt] seeded experts := ⟨expertRun, expertSafe⟩
    have sharedTrace : Trace (profile rest) bounds sharedCode experts shared.val :=
      ⟨shared.property,
        shared_safe rest bounds experts expertRegs.shared valid.sharedGate valid.sharedUp valid.sharedDown valid.output⟩
    exact ⟨shared.val, expertTrace.concat sharedTrace, final⟩

#axiomsClean run_expert_tail

private theorem run_dispatch_suffix (rest : Algebra Carrier) (candidate : Bool) (bounds : RegionName → Nat)
    (valid : Bounds bounds) (selected : State Carrier) (selectionRegs : RoutingRegisters selected (remainingWords 6))
    (selectionValues : Routed selected.mem 6) (selectionInputs : SampleMemory selected.mem) :
    ∃ t, Trace (profile rest) bounds (afterDispatch candidate) selected t ∧
      t.mem "out" 0 = Cell.mk .bf16 (value16 (weight16 candidate)) := by
  obtain ⟨seeded, before, ready, clear⟩ :=
    run_probability_stage rest candidate bounds valid selected selectionRegs selectionValues selectionInputs
  obtain ⟨final, after, word⟩ := run_expert_tail rest candidate bounds valid seeded ready clear
  exact ⟨final, before.concat after, word⟩

#axiomsClean run_dispatch_suffix

theorem run_source (rest : Algebra Carrier) (candidate : Bool) (bounds : RegionName → Nat)
    (valid : Bounds bounds) (s : State Carrier) (sample : SampleMemory s.mem) :
    ∃ t, run (profile rest) (program candidate) s=some t ∧
      Safety.traceSafeList (profile rest) bounds (program candidate) s ∧
      t.mem "out" 0=Cell.mk .bf16 (value16 (weight16 candidate)) := by
  obtain ⟨selected, before, regs, routed, inputs⟩ := run_routing_prefix rest bounds valid s sample
  obtain ⟨output, after, cell⟩ := run_dispatch_suffix rest candidate bounds valid selected regs routed inputs
  have trace : Trace (profile rest) bounds (program candidate) s output :=
    Eq.mp (congrArg (fun code => Trace (profile rest) bounds code s output) (group_code candidate).symm)
      (before.concat after)
  exact ⟨output, trace.ran, trace.safe, cell⟩

#axiomsClean run_source
end
end VeriTile.Triton.FP.MoETopKRenorm
