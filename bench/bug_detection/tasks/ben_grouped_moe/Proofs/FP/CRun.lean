import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CExperts
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GRun

/-! The whole candidate kernel on the sample input leaves `out[0] = 129/128`. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.GroupedMoE (packing groupedBranches groupedPrefix candidate_factors)
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 9000000
set_option linter.unusedVariables false

theorem prefix_code : groupedPrefix=beforeDispatch++probabilityCode Bool.false := rfl

theorem loop_start (t : State Ext) (ready : DispatchReady t) (clear : ∀ j : Fin 16, cleared t.mem j) :
    LoopReady t 0 := by
  refine ⟨ready.shared,ready.sample,⟨?_,?_⟩,?_⟩
  · intro token inside slot slotInside
    exact ready.index ⟨token,inside⟩ slot slotInside
  · intro token inside slot slotInside
    exact ready.probability ⟨token,inside⟩ ⟨slot,slotInside⟩
  · have h := clear 0 0
    simp only [show (0 : Fin 16).val=0 from rfl, show (0 : Fin 2048).val=0 from rfl] at h
    rw [h]
    simp [candReal]

attribute [local irreducible] sharedStage in
theorem run_candidate (rest : Algebra Ext) (b : RegionName → Nat) (valid : CBounds b)
    (s : State Ext) (sample : SampleMemory s.mem) :
    ∃ t, run (profile rest) VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate.surfaceBody s=some t ∧
      Safety.traceSafeList (profile rest) b
        VeriTile.Bench.BugDetection.ben_grouped_moe.Kernels.candidate.surfaceBody s ∧
      t.mem "out" 0=Cell.mk .bf16 (Ext.fin (129/128)) := by
  obtain ⟨selected,before,regs,routed,inputs⟩ := run_routing_prefix rest b valid.base s sample
  obtain ⟨seeded,probability,ready,clear⟩ :=
    run_probability_stage rest b valid.base selected regs routed inputs
  obtain ⟨looped,loop,done⟩ := run_candidate_experts rest b valid seeded (loop_start seeded ready clear)
  have final := shared_preserves rest looped done.shared done.sample (candReal 128) done.out (cand_kept 128)
  have sharedTrace : Trace (profile rest) b sharedCode looped (sharedStage rest looped done.shared).val :=
    ⟨(sharedStage rest looped done.shared).property,
      shared_safe rest b looped done.shared valid.base.sharedGate valid.base.sharedUp valid.base.sharedDown
        valid.base.output⟩
  have whole := ((before.concat probability).concat loop).concat sharedTrace
  rw [← prefix_code, ← candidate_factors] at whole
  refine ⟨_,whole.ran,whole.safe,?_⟩
  rw [final]
  simp [candReal]

#axiomsClean run_candidate
end
end VeriTile.Triton.FP.GroupedMoE.OnG
