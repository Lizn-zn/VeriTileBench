import VeriTile.Triton.Float.StructuralSafetyLoops
import bench.support.FP.Rounded.Model
import bench.support.FP.SiluExpansion
import bench.support.FP.DenseTile
import bench.bug_detection.RoundedKernelPair
import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.KernelReplay
import bench.support.FP.Rounded.Single
import bench.support.FP.Rounded.SingleRows
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.StableTopK.Trace
import bench.support.FP.Lemmas.MoEPacked.Source
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtFullSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericFrames
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericLoop
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericReadback
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericSafety
import bench.support.FP.Lemmas.FiniteMaskAttention.ExtGenericStages
import bench.support.FP.Lemmas.FiniteMaskAttention.GenericStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtGraph
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtReadLane
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtSafety
import bench.support.FP.Lemmas.BF16AttentionSoftmax.ExtStages
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Rounded
import bench.support.FP.Lemmas.BF16AttentionSoftmax.Source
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
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NPackStore
import bench.support.FP.Lemmas.MoEPacked.NProbability
import bench.support.FP.Lemmas.MoEPacked.NSlot
import bench.support.FP.Lemmas.MoEPacked.NSlotScan
import bench.support.FP.Lemmas.MoEPacked.NToken
import bench.support.FP.Lemmas.MoEPacked.NWords
import bench.support.FP.Lemmas.MoEPacked.PackSource
import bench.support.FP.Lemmas.MoEPacked.PrefixSource
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.support.FP.Lemmas.MoERouterBF16.NExpertModel
import bench.support.FP.Lemmas.MoERouterBF16.NExpertValues
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NMatrixTrace
import bench.support.FP.Lemmas.MoERouterBF16.NProbabilityTrace
import bench.support.FP.Lemmas.MoERouterBF16.NProbabilityWords
import bench.support.FP.Lemmas.MoERouterBF16.NRouteLoop
import bench.support.FP.Lemmas.MoERouterBF16.NRouteMemory
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.MoERouterBF16.NScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 20000
set_option maxHeartbeats 9000000

theorem pack_loop (M : Algebra Ext) (tokens expert nextIndex : Nat) (b : RegionName→Nat)
    (inside : nextIndex≤tokens) (hi : tokens*6≤b "route_index") (hp : tokens*6≤b "route_prob")
    (ht : tokens≤b "packed_token") (hw : tokens≤b "packed_weight") (s : State Ext)
    (current : s.regs .nat [] "expert"=some (fun _=>expert))
    (count : s.regs .nat [] "count"=some (fun _=>packAmount expert nextIndex)) (word : Ext)
    (routes : RouteCells tokens word s.mem)
    (prefixCells : PackedCells (packAmount expert nextIndex) (M.fp32Load word) s.mem) :
    ∃ t, range M "token" nextIndex tokens 1 (tokenCode tokens) s=some t ∧
      Safety.rangeSafe M b "token" nextIndex tokens 1 (tokenCode tokens) s ∧
      t.regs .nat [] "count"=some (fun _=>packAmount expert tokens) ∧
      PackedCells (packAmount expert tokens) (M.fp32Load word) t.mem ∧
      (∀ (r : RegionName) i, r≠"packed_token" → r≠"packed_weight" → t.mem r i=s.mem r i) ∧
      (∀ d shape (n : RegName), n≠"token" → n≠"count" → n∉slotRegisters → t.regs d shape n=s.regs d shape n) := by
  by_cases keep : nextIndex<tokens
  · obtain ⟨after,taken,nextCount,nextCells,mem,regs⟩ :=
      token_run M tokens expert nextIndex b keep hi hp ht hw s current count word routes prefixCells
    have nextExpert : after.regs .nat [] "expert"=some (fun _=>expert) := by
      rw [regs .nat [] "expert" (by decide) (by decide) (by decide)]
      exact current
    have nextRoutes : RouteCells tokens word after.mem := by
      constructor
      · intro row bound slot valid
        rw [mem "route_index" _ (by decide) (by decide)]
        exact routes.index row bound slot valid
      · intro row bound slot valid
        rw [mem "route_prob" _ (by decide) (by decide)]
        exact routes.weight row bound slot valid
    obtain ⟨t,ran,safe,finalCount,finalCells,tailMem,tailRegs⟩ := pack_loop M tokens expert (nextIndex+1) b
      (by omega) hi hp ht hw after nextExpert nextCount word nextRoutes nextCells
    refine ⟨t,?_,?_,finalCount,finalCells,?_,?_⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,keep,if_true,taken.ran,bind,Option.bind,ran]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,keep,if_true,taken.ran]
      exact ⟨taken.safe,safe⟩
    · intro r i unchangedT unchangedW
      exact (tailMem r i unchangedT unchangedW).trans (mem r i unchangedT unchangedW)
    · intro d shape n unchangedT unchangedC unchangedS
      exact (tailRegs d shape n unchangedT unchangedC unchangedS).trans (regs d shape n unchangedT unchangedC unchangedS)
  · have done : nextIndex=tokens := by omega
    subst nextIndex
    exact ⟨s,by rw [range.eq_1]; simp,by rw [Safety.rangeSafe.eq_1]; simp,count,prefixCells,
      fun _ _ _ _=>rfl,fun _ _ _ _ _ _=>rfl⟩
termination_by tokens-nextIndex
decreasing_by omega

theorem pack_trace (M : Algebra Ext) (tokens expert : Nat) (b : RegionName→Nat)
    (hi : tokens*6≤b "route_index") (hp : tokens*6≤b "route_prob")
    (ht : tokens≤b "packed_token") (hw : tokens≤b "packed_weight") (s : State Ext)
    (current : s.regs .nat [] "expert"=some (fun _=>expert)) (axes : Axes tokens s)
    (word : Ext) (routes : RouteCells tokens word s.mem) :
    ∃ t, Trace M b (packCode tokens) s t ∧
      t.regs .nat [] "count"=some (fun _=>packAmount expert tokens) ∧
      PackedCells (packAmount expert tokens) (M.fp32Load word) t.mem ∧
      t.regs .nat [] "expert"=some (fun _=>expert) ∧ Axes tokens t ∧
      t.regs .bf16 [tokens,2048] "x"=s.regs .bf16 [tokens,2048] "x" ∧
      (∀ (r : RegionName) i, r≠"packed_token" → r≠"packed_weight" → t.mem r i=s.mem r i) := by
  let start := resetCount s
  have ran : Trace M b (packInit tokens) s start := ⟨initial_count M tokens s,initial_safe M tokens b s⟩
  have expertStart : start.regs .nat [] "expert"=some (fun _=>expert) := by simpa [start,resetCount,State.setReg] using current
  have countStart : start.regs .nat [] "count"=some (fun _=>packAmount expert 0) := by
    simp [start,resetCount,packAmount,State.setReg]
  have empty : PackedCells (packAmount expert 0) (M.fp32Load word) start.mem := by
    simpa [packAmount] using packed_empty (M.fp32Load word) start.mem
  obtain ⟨done,selected,safe,count,cells,memory,regs⟩ := pack_loop M tokens expert 0 b (Nat.zero_le _)
    hi hp ht hw start expertStart countStart word routes empty
  refine ⟨done,?_,count,cells,?_,?_,?_,memory⟩
  · rw [pack_parts]
    exact ran.concat (Trace.rangeStmt selected safe)
  · rw [regs .nat [] "expert" (by decide) (by decide) (by decide)]
    exact expertStart
  · constructor
    · rw [regs .nat [tokens] "t" (by decide) (by decide) (by decide)]
      simpa [start,resetCount,State.setReg] using axes.tokensAxis
    · rw [regs .nat [2048] "h" (by decide) (by decide) (by decide)]
      simpa [start,resetCount,State.setReg] using axes.hidden
    · rw [regs .nat [128] "e" (by decide) (by decide) (by decide)]
      simpa [start,resetCount,State.setReg] using axes.experts
    · rw [regs .nat [6] "j" (by decide) (by decide) (by decide)]
      simpa [start,resetCount,State.setReg] using axes.slots
    · rw [regs .nat [640] "k" (by decide) (by decide) (by decide)]
      simpa [start,resetCount,State.setReg] using axes.intermediate
  · rw [regs .bf16 [tokens,2048] "x" (by decide) (by decide) (by decide)]
    simp [start,resetCount,State.setReg]

#axiomsClean pack_loop
#axiomsClean pack_trace
end
end VeriTile.Triton.FP.MoEPacked.OnN

