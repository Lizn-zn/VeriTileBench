import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.Source
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSharedOutput
import bench.support.FP.KernelReplay
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtWords
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 24500
set_option maxHeartbeats 8500000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def prefixCode := MoETopKRenorm.setupCode++(MoETopKRenorm.scoreCode++
  ([MoETopKRenorm.routingStmt]++probabilityCode Bool.false))

theorem candidate_split :
    candidateCode=prefixCode++([candidateExperts]++MoETopKRenorm.sharedCode) := by
  rw [candidate_code]
  simp only [prefixCode,List.append_assoc]

attribute [local irreducible] setupStage scoreStage probStage in
theorem prefix_ready (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b)
    (s : State Ext) (sample : SampleMemory s.mem) :
    ∃ seeded, run (MoETopKRenorm.OnExt.profile rest) prefixCode s=some seeded ∧
      Safety.traceSafeList (MoETopKRenorm.OnExt.profile rest) b prefixCode s ∧
      MoETopKRenorm.OnExt.DispatchReady Bool.false seeded ∧ ∀ j : Fin 16, cleared seeded.mem j := by
  inline_lets =>
    let first := setupStage (MoETopKRenorm.OnExt.profile rest) s
    have firstAxes := setup_axes (MoETopKRenorm.OnExt.profile rest) s
    let scored := scoreStage rest first.val firstAxes
    have same : scored.val.mem=s.mem := (score_memory rest first.val firstAxes).trans
      (setup_memory (MoETopKRenorm.OnExt.profile rest) s)
    have inputs : SampleMemory scored.val.mem := by rw [same]; exact sample
    have regs : RoutingRegisters scored.val (remainingWords 0) := by
      have known := score_registers rest first.val firstAxes
      have init : scores rest first.val.mem=remainingWords 0 :=
        initial_words rest first.val.mem (by rw [setup_memory]; exact sample)
      rw [init] at known
      exact known
    obtain ⟨selected,selectionRun,selectionSafe,selectionRegs,selectionValues,selectionInputs⟩ :=
      run_routing rest b valid.index valid.score scored.val regs inputs
    let seeded := probStage (MoETopKRenorm.OnExt.profile rest) Bool.false selected selectionRegs.axes
    have dispatch := after_probability rest Bool.false selected selectionRegs selectionInputs selectionValues
    have clear : ∀ j : Fin 16, cleared seeded.val.mem j :=
      zero_written rest Bool.false selected selectionRegs.axes
    refine ⟨seeded.val,?_,?_,dispatch,clear⟩
    · unfold prefixCode
      exact append_run _ _ _ _ _ _ first.property
        (append_run _ _ _ _ _ _ scored.property (append_run _ _ _ _ _ _ selectionRun seeded.property))
    · unfold prefixCode
      refine append_safe _ _ _ _ _ _ first.property (setup_safe (MoETopKRenorm.OnExt.profile rest) b s) ?_
      refine append_safe _ _ _ _ _ _ scored.property (score_safe rest b valid.token valid.router first.val firstAxes) ?_
      exact append_safe _ _ _ _ _ _ selectionRun selectionSafe
        (probability_safe (MoETopKRenorm.OnExt.profile rest) Bool.false b valid.score valid.probability valid.output
          selected selectionRegs.axes)


end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
