import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NExpertLoops
import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NSharedOutput
import bench.support.FP.Lemmas.StableTopK.Trace
import bench.support.FP.KernelReplay
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.FlashAttentionAccum.Rounded
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.CausalMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.CausalMaskAttention.Model
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Numerics
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.DotWords
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoETopKRenorm.Source

namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option maxRecDepth 23000
set_option maxHeartbeats 7600000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


attribute [local irreducible] List.finRange TileShape.allIndices

theorem after_probability (rest : Algebra Ext) (s : State Ext)
    (ready : RoutingRegisters s (remainingWords 6)) (sample : SampleMemory s.mem) (routed : Routed s.mem 6) :
    DispatchReady Bool.false (probStage (profile rest) Bool.false s ready.axes).val := by
  inline_lets =>
    let next := probStage (profile rest) Bool.false s ready.axes
    have frame (r : RegionName) (i : Nat) (out : r≠"out") (prob : r≠"route_prob") :
        next.val.mem r i=s.mem r i :=
      probability_frame rest Bool.false s ready.axes r i out prob
    have memoryX : xValues next.val.mem=xValues s.mem := by
      funext i
      exact congrArg (fun c : Cell Ext => c.read .bf16)
        (frame "x" (i.1.val * 2048 + i.2.1.val) (by decide) (by decide))
    have regX : next.val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
      simp [next,probStage,probabilityState,probabilityRegs,matrixScatter,State.setReg,State.scatter_regs]
    constructor
    · exact ⟨probability_axes rest Bool.false s ready.axes,regX.trans (ready.x.trans (congrArg some memoryX.symm))⟩
    · exact preserve_sample s.mem next.val.mem sample (fun r i out _ _ prob=>frame r i out prob)
    · intro i j h
      rw [frame "route_index" _ (by decide) (by decide)]
      exact routed.index i j h
    · exact probability_written rest s ready.axes routed

def beforeDispatch := setupCode ++ (scoreCode ++ [routingStmt])
def afterDispatch (candidate : Bool) := probabilityCode candidate ++ ([expertStmt] ++ sharedCode)

theorem group_code (candidate : Bool) : program candidate = beforeDispatch ++ afterDispatch candidate := by
  exact (program_code candidate).trans
    (by simp only [beforeDispatch, afterDispatch, List.append_assoc])

attribute [local irreducible] setupStage scoreStage in
theorem run_routing_prefix (rest : Algebra Ext) (bounds : RegionName → Nat)
    (valid : Bounds bounds) (s : State Ext) (sample : SampleMemory s.mem) :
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


attribute [local irreducible] probStage in
theorem run_probability_stage (rest : Algebra Ext) (bounds : RegionName → Nat)
    (valid : Bounds bounds) (selected : State Ext) (selectionRegs : RoutingRegisters selected (remainingWords 6))
    (selectionValues : Routed selected.mem 6) (selectionInputs : SampleMemory selected.mem) :
    ∃ t, Trace (profile rest) bounds (probabilityCode Bool.false) selected t ∧
      DispatchReady Bool.false t ∧ ∀ j : Fin 16, cleared t.mem j := by
  inline_lets =>
    let seeded := probStage (profile rest) Bool.false selected selectionRegs.axes
    have dispatch := after_probability rest selected selectionRegs selectionInputs selectionValues
    have clear : ∀ j : Fin 16, cleared seeded.val.mem j :=
      zero_written rest Bool.false selected selectionRegs.axes
    have probabilityTrace : Trace (profile rest) bounds (probabilityCode Bool.false) selected seeded.val :=
      ⟨seeded.property, probability_safe (profile rest) Bool.false bounds valid.score valid.probability
        valid.output selected selectionRegs.axes⟩
    exact ⟨seeded.val, probabilityTrace, dispatch, clear⟩


attribute [local irreducible] sharedStage in
theorem run_expert_tail (rest : Algebra Ext) (candidate : Bool) (bounds : RegionName → Nat)
    (valid : Bounds bounds) (seeded : State Ext) (dispatch : DispatchReady candidate seeded)
    (clear : ∀ j : Fin 16, cleared seeded.mem j) :
    ∃ t, Trace (profile rest) bounds ([expertStmt] ++ sharedCode) seeded t ∧
      t.mem "out" 0 = Cell.mk .bf16 (value16 (out16 candidate)) := by
  inline_lets =>
    obtain ⟨experts,expertRun,expertSafe,expertRegs,expertWord⟩ :=
      run_experts rest candidate bounds valid seeded dispatch clear
    let shared := sharedStage rest experts expertRegs.shared
    have final := shared_preserves rest experts expertRegs.shared expertRegs.sample _ expertWord (out_kept candidate)
    have expertTrace : Trace (profile rest) bounds [expertStmt] seeded experts := ⟨expertRun, expertSafe⟩
    have sharedTrace : Trace (profile rest) bounds sharedCode experts shared.val :=
      ⟨shared.property,
        shared_safe rest bounds experts expertRegs.shared valid.sharedGate valid.sharedUp valid.sharedDown valid.output⟩
    exact ⟨shared.val, expertTrace.concat sharedTrace, final⟩


theorem run_dispatch_suffix (rest : Algebra Ext) (bounds : RegionName → Nat)
    (valid : Bounds bounds) (selected : State Ext) (selectionRegs : RoutingRegisters selected (remainingWords 6))
    (selectionValues : Routed selected.mem 6) (selectionInputs : SampleMemory selected.mem) :
    ∃ t, Trace (profile rest) bounds (afterDispatch Bool.false) selected t ∧
      t.mem "out" 0 = Cell.mk .bf16 (value16 (out16 Bool.false)) := by
  obtain ⟨seeded, before, ready, clear⟩ :=
    run_probability_stage rest bounds valid selected selectionRegs selectionValues selectionInputs
  obtain ⟨final, after, word⟩ := run_expert_tail rest Bool.false bounds valid seeded ready clear
  exact ⟨final, before.concat after, word⟩


theorem run_source (rest : Algebra Ext) (bounds : RegionName → Nat)
    (valid : Bounds bounds) (s : State Ext) (sample : SampleMemory s.mem) :
    ∃ t, run (profile rest) (program Bool.false) s=some t ∧
      Safety.traceSafeList (profile rest) bounds (program Bool.false) s ∧
      t.mem "out" 0=Cell.mk .bf16 (value16 (out16 Bool.false)) := by
  obtain ⟨selected, before, regs, routed, inputs⟩ := run_routing_prefix rest bounds valid s sample
  obtain ⟨output, after, cell⟩ := run_dispatch_suffix rest bounds valid selected regs routed inputs
  have trace : Trace (profile rest) bounds (program Bool.false) s output :=
    Eq.mp (congrArg (fun code => Trace (profile rest) bounds code s output) (group_code Bool.false).symm)
      (before.concat after)
  exact ⟨output, trace.ran, trace.safe, cell⟩


end
end VeriTile.Triton.FP.MoETopKRenorm.OnN
