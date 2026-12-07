import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtLoops
import bench.support.FP.Lemmas.MoETopKRenorm.ExtSharedOutput
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtPrefix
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


theorem preserves (rest : Algebra Ext) (s : State Ext) (ready : SharedReady s) (sample : SampleMemory s.mem)
    (prev : s.mem "out" 0=Cell.mk .bf16 (value16 candidateWord)) :
    (sharedStage (extra rest) s ready).val.mem "out" 0=Cell.mk .bf16 (value16 candidateWord) := by
  exact shared_preserves (extra rest) s ready sample candidateReal prev

attribute [local irreducible] sharedStage in
theorem suffix (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b)
    (s : State Ext) (ready : MoETopKRenorm.OnExt.DispatchReady Bool.false s)
    (clear : ∀ j : Fin 16, cleared s.mem j) :
    ∃ t, run (profile rest) ([candidateExperts]++MoETopKRenorm.sharedCode) s=some t ∧
      Safety.traceSafeList (profile rest) b ([candidateExperts]++MoETopKRenorm.sharedCode) s ∧
      t.mem "out" 0=Cell.mk .bf16 (value16 candidateWord) := by
  inline_lets =>
    obtain ⟨experts,expertRun,expertSafe,expertRegs,expertWord⟩ := run_experts rest b valid s ready clear
    let shared := sharedStage (extra rest) experts expertRegs.shared
    refine ⟨shared.val,?_,?_,
      preserves rest experts expertRegs.shared expertRegs.sample expertWord⟩
    · exact append_run _ _ _ _ _ _ expertRun shared.property
    · exact append_safe _ _ _ _ _ _ expertRun expertSafe
        (shared_safe (extra rest) b experts expertRegs.shared valid.sharedGate valid.sharedUp valid.sharedDown valid.output)

theorem candidate_run (rest : Algebra Ext) (b : RegionName → Nat) (valid : Bounds b)
    (s : State Ext) (sample : SampleMemory s.mem) :
    ∃ t, run (profile rest) candidateCode s=some t ∧
      Safety.traceSafeList (profile rest) b candidateCode s ∧
      t.mem "out" 0=Cell.mk .bf16 (value16 candidateWord) := by
  obtain ⟨seeded,before,prefixSafe,ready,clear⟩ := prefix_ready (extra rest) b valid s sample
  obtain ⟨t,tail,tailSafe,word⟩ := suffix rest b valid seeded ready clear
  rw [candidate_split]
  exact ⟨t,append_run _ _ _ _ _ _ before tail,append_safe _ _ _ _ _ _ before prefixSafe tailSafe,word⟩


end
end VeriTile.Triton.FP.MoEProbabilitiesOnInput.OnExt
