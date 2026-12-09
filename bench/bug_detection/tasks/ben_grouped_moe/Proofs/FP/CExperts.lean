import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.CLoop

/-! All 128 iterations of the candidate's expert loop. -/
namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.GroupedMoE (packing groupedBranches)
open VeriTile.Triton.FP.MoETopKRenorm
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option maxRecDepth 30000
set_option maxHeartbeats 9000000
set_option linter.unusedVariables false

theorem expert_loop (rest : Algebra Ext) (b : RegionName → Nat) (valid : CBounds b)
    (expert : Nat) (limit : expert≤128) (s : State Ext) (ready : LoopReady s expert) :
    ∃ t, range (profile rest) "expert" expert 128 1 (packing++groupedBranches) s=some t ∧
      Safety.rangeSafe (profile rest) b "expert" expert 128 1 (packing++groupedBranches) s ∧
      LoopReady t 128 := by
  by_cases inside : expert<128
  · obtain ⟨mid,one,more⟩ := expert_body rest b valid expert inside s ready
    obtain ⟨last,runTail,safeTail,result⟩ := expert_loop rest b valid (expert+1) (by omega) mid more
    refine ⟨last,?_,?_,result⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,bind,Option.bind,one.ran,runTail]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,one.ran]
      exact ⟨one.safe,safeTail⟩
  · have eq : expert=128 := by omega
    subst expert
    refine ⟨s,?_,?_,ready⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 128-expert
decreasing_by omega

theorem run_candidate_experts (rest : Algebra Ext) (b : RegionName → Nat) (valid : CBounds b)
    (s : State Ext) (ready : LoopReady s 0) :
    ∃ t, Trace (profile rest) b
      [.forRangeDyn "expert" (.constNat 0) (.constNat 128) (.constNat 1) (packing++groupedBranches)] s t ∧
      LoopReady t 128 := by
  obtain ⟨t,ran,safe,result⟩ := expert_loop rest b valid 0 (by decide) s ready
  exact ⟨t,Trace.rangeStmt ran safe,result⟩

end
end VeriTile.Triton.FP.GroupedMoE.OnG
