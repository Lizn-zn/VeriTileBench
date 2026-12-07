import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.CWeights
import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NSourceGraph

/-! The whole candidate kernel of `moe_router_bf16` on the sample input, and
both launches side by side. -/
namespace VeriTile.Triton.FP.MoETopKRenorm.OnN.Cand
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
open VeriTile.Triton.FP.MoERouterBF16 (candidateCode scoringCode routeStmt routeCode weightsCode candidate_code
  reference_source)
open VeriTile.Bench.BugDetection.moe_router_bf16 (Kernels.original Kernels.candidate)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 9000000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false

attribute [local irreducible] List.finRange TileShape.allIndices

attribute [local irreducible] setupStage scoreStage weightStage in
theorem run_candidate (rest : Algebra Ext) (bounds : RegionName → Nat)
    (valid : Bounds bounds) (s : State Ext) (sample : SampleMemory s.mem) :
    ∃ t, run (profile rest) candidateCode s=some t ∧
      Safety.traceSafeList (profile rest) bounds candidateCode s ∧
      t.mem "out" 0=Cell.mk .bf16 (value16 (out16 Bool.true)) := by
  let first := setupStage (profile rest) s
  have firstAxes := setup_axes (profile rest) s
  let scored := scoreStage rest first.val firstAxes
  have same : scored.val.mem=s.mem := (score_memory rest first.val firstAxes).trans (setup_memory (profile rest) s)
  have scoredInputs : SampleMemory scored.val.mem := by rw [same]; exact sample
  have retained : Registers scored.val (remaining 0) := by
    have regs := score_registers rest first.val firstAxes
    have init : scores rest first.val.mem=remaining 0 :=
      initial_words rest first.val.mem (by rw [setup_memory]; exact sample)
    rw [init] at regs
    exact regs
  obtain ⟨selected,selectionRun,selectionSafe,selectionRegs,selectionValues,selectionInputs⟩ :=
    run_routing rest bounds valid.index valid.score scored.val retained scoredInputs
  let seeded := weightStage rest selected selectionRegs.axes
  have dispatch := after_weights rest selected selectionRegs selectionInputs selectionValues
  have clear : ∀ j : Fin 16, cleared seeded.val.mem j := zero_written rest selected selectionRegs.axes
  obtain ⟨final, tail, word⟩ := run_expert_tail rest Bool.true bounds valid seeded.val dispatch clear
  have setupTrace : Trace (profile rest) bounds setupCode s first.val :=
    ⟨first.property, setup_safe (profile rest) bounds s⟩
  have scoreTrace : Trace (profile rest) bounds scoringCode first.val scored.val :=
    ⟨scored.property, score_safe rest bounds valid.token valid.router first.val firstAxes⟩
  have routeTrace : Trace (profile rest) bounds [routeStmt] scored.val selected :=
    ⟨selectionRun, selectionSafe⟩
  have weightTrace : Trace (profile rest) bounds weightsCode selected seeded.val :=
    ⟨seeded.property, weight_safe rest bounds valid.score valid.probability valid.output selected selectionRegs.axes⟩
  have whole := setupTrace.concat (scoreTrace.concat (routeTrace.concat (weightTrace.concat tail)))
  have trace : Trace (profile rest) bounds candidateCode s final :=
    Eq.mp (congrArg (fun code => Trace (profile rest) bounds code s final) candidate_code.symm) whole
  exact ⟨final, trace.ran, trace.safe, word⟩

/-- The two launches of the task. -/
def launch (kernel : ComputeKernel) : Invocation Ext := {kernel:=kernel,backend:=back,pids:=fun _=>0}

theorem executions :
    ScheduleSafe bounds [launch Kernels.original] witnessState ∧
    ScheduleSafe bounds [launch Kernels.candidate] witnessState ∧
    ∃ left right, runSchedule [launch Kernels.original] witnessState=some left ∧
      runSchedule [launch Kernels.candidate] witnessState=some right ∧
      left.mem "out" 0=Cell.mk .bf16 (value16 (out16 Bool.false)) ∧
      right.mem "out" 0=Cell.mk .bf16 (value16 (out16 Bool.true)) := by
  have old : launch Kernels.original = job back Bool.false := by
    unfold launch job
    rw [reference_source]
  obtain ⟨oldSafe, left, oldRun, oldWord⟩ := original_execution back
  obtain ⟨right,newRun,newSafe,newWord⟩ :=
    run_candidate back bounds accesses ((launch Kernels.candidate).initial witnessState) (witness_sample _)
  refine ⟨?_,?_,left,right,?_,?_,oldWord,newWord⟩
  · rw [old]; exact oldSafe
  · rw [scheduleSafe_singleton]; exact newSafe
  · rw [old]; exact oldRun
  · rw [runSchedule_singleton]; exact newRun

end
end VeriTile.Triton.FP.MoETopKRenorm.OnN.Cand
