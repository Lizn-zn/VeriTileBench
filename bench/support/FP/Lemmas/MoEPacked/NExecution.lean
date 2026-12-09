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
import bench.support.FP.Lemmas.MaskFill.ExtGenericStages
import bench.support.FP.Lemmas.MaskFill.GenericLoop
import bench.support.FP.Lemmas.MaskFill.GenericReadback
import bench.support.FP.Lemmas.MaskFill.GenericStages
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.Profile
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.OnlineSoftmax.Model
import bench.support.FP.Lemmas.MoEPacked.NActivation
import bench.support.FP.Lemmas.MoEPacked.NCases
import bench.support.FP.Lemmas.MoEPacked.NChoice
import bench.support.FP.Lemmas.MoEPacked.NDown
import bench.support.FP.Lemmas.MoEPacked.NDownWords
import bench.support.FP.Lemmas.MoEPacked.NGateLoads
import bench.support.FP.Lemmas.MoEPacked.NGateOriginal
import bench.support.FP.Lemmas.MoEPacked.NGateSplit
import bench.support.FP.Lemmas.MoEPacked.NGateStage
import bench.support.FP.Lemmas.MoEPacked.NGateWords
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NLayout
import bench.support.FP.Lemmas.MoEPacked.NPackLoop
import bench.support.FP.Lemmas.MoEPacked.NPackStore
import bench.support.FP.Lemmas.MoEPacked.NPrefix
import bench.support.FP.Lemmas.MoEPacked.NProbability
import bench.support.FP.Lemmas.MoEPacked.NProbabilityWords
import bench.support.FP.Lemmas.MoEPacked.NProject
import bench.support.FP.Lemmas.MoEPacked.NProjectionInput
import bench.support.FP.Lemmas.MoEPacked.NRouteExecution
import bench.support.FP.Lemmas.MoEPacked.NRouteLoop
import bench.support.FP.Lemmas.MoEPacked.NRouteMemory
import bench.support.FP.Lemmas.MoEPacked.NScore
import bench.support.FP.Lemmas.MoEPacked.NScoreWords
import bench.support.FP.Lemmas.MoEPacked.NShared
import bench.support.FP.Lemmas.MoEPacked.NSharedFinish
import bench.support.FP.Lemmas.MoEPacked.NSlot
import bench.support.FP.Lemmas.MoEPacked.NSlotScan
import bench.support.FP.Lemmas.MoEPacked.NToken
import bench.support.FP.Lemmas.MoEPacked.NWords
import bench.support.FP.Lemmas.MoEPacked.PackSource
import bench.support.FP.Lemmas.MoEPacked.PrefixSource
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.support.FP.Lemmas.MoERouterBF16.NExpertAlgebra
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
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 25000
set_option maxHeartbeats 13000000
attribute [local irreducible] ComputeKernel.surfaceBody

structure ExpertInvariant (packed : Bool) (tokens cursor : Nat) (s : State Ext) : Prop where
  axes : SharedReady tokens s
  sample : SampleMemory s.mem
  routes : RouteCells tokens (value32 routeWeight) s.mem
  outcome : s.mem "out" 0=Cell.mk .bf16 (value16 (beforeExpert packed cursor))

def workBody (packed : Bool) (tokens : Nat) := packCode tokens++projections packed tokens

theorem advance_expert (rest : Algebra Ext) (packed : Bool) (tokens cursor : Nat)
    (many : 1<tokens) (cursorFits : cursor<128) (b : RegionName→Nat) (valid : Fits tokens b)
    (s : State Ext) (initial : ExpertInvariant packed tokens cursor s) :
    ∃ t, Trace (profile rest) b (workBody packed tokens) (s.setReg "expert" .nat [] (fun _=>cursor)) t ∧
      ExpertInvariant packed tokens (cursor+1) t := by
  let M := profile rest
  let current := s.setReg "expert" .nat [] (fun _=>cursor)
  have expert : current.regs .nat [] "expert"=some (fun _=>cursor) := by simp [current,State.setReg]
  have axes : Axes tokens current := by
    constructor <;> simp [current,State.setReg,initial.axes.axes.tokensAxis,initial.axes.axes.hidden,
      initial.axes.axes.experts,initial.axes.axes.slots,initial.axes.axes.intermediate]
  obtain ⟨staged,packedTrace,count,cells,stageExpert,stagedAxes,stagedX,frame⟩ :=
    pack_trace M tokens cursor b valid.index valid.probability valid.packedIndex valid.packedWeight current
      expert axes (value32 routeWeight) initial.routes
  have firstFrame (r : RegionName) (i : Nat) (h : r≠"packed_token") (w : r≠"packed_weight") :
      staged.mem r i=s.mem r i := frame r i h w
  have fixedInputs (r : RegionName) (i : Nat) (present : r∈inputRegions) :
      staged.mem r i=s.mem r i := by
    have notScratch : r≠"packed_token" ∧ r≠"packed_weight" := by
      simp [inputRegions] at present
      rcases present with h|h|h|h|h|h|h|h <;> subst r <;> decide
    exact firstFrame r i notScratch.1 notScratch.2
  have stagedSample : SampleMemory staged.mem := preserve_inputs s.mem _ initial.sample fixedInputs
  have stagedRoutes : RouteCells tokens (value32 routeWeight) staged.mem := by
    constructor
    · intro row hr slot hs
      rw [firstFrame "route_index" _ (by decide) (by decide)]
      exact initial.routes.index row hr slot hs
    · intro row hr slot hs
      rw [firstFrame "route_prob" _ (by decide) (by decide)]
      exact initial.routes.weight row hr slot hs
  have stagedReady : SharedReady tokens staged := by
    refine ⟨stagedAxes,?_⟩
    have equal : xValues tokens staged.mem=xValues tokens s.mem := by
      funext i
      exact congrArg (Cell.read .bf16) (firstFrame "x" (i.1.val*2048+i.2.1.val) (by decide) (by decide))
    rw [equal,stagedX]
    simpa [current,State.setReg] using initial.axes.x
  have stagedOut : staged.mem "out" 0=Cell.mk .bf16 (value16 (beforeExpert packed cursor)) := by
    rw [firstFrame "out" _ (by decide) (by decide)]
    exact initial.outcome
  by_cases active : cursor<6
  · have rows : staged.regs .nat [] "count"=some (fun _=>tokens) := by
      simpa [packAmount,active] using count
    have packedRows : PackedCells tokens (value32 packedWeight) staged.mem := by
      simpa [packAmount,active,load_weight,M] using cells
    obtain ⟨t,next,ready,stays,outcome⟩ := projected_expert rest packed tokens cursor (by omega) cursorFits b valid
      staged stagedReady stageExpert packedRows stagedSample stagedOut
    have trace := full_selected_branch M b packed tokens many staged t rows next
    refine ⟨t,packedTrace.concat trace,⟨ready,?_,?_,outcome⟩⟩
    · apply preserve_inputs staged.mem _ stagedSample
      intro r i present
      have stable : r≠"out" := by
        simp [inputRegions] at present
        rcases present with h|h|h|h|h|h|h|h <;> subst r <;> decide
      exact stays r i stable
    · constructor
      · intro row hr slot hs
        rw [stays "route_index" _ (by decide)]
        exact stagedRoutes.index row hr slot hs
      · intro row hr slot hs
        rw [stays "route_prob" _ (by decide)]
        exact stagedRoutes.weight row hr slot hs
  · have nothing : staged.regs .nat [] "count"=some (fun _=>0) := by
      simpa [packAmount,active] using count
    have trace := no_selected_branch M b packed tokens staged nothing
    refine ⟨staged,packedTrace.concat trace,⟨stagedReady,stagedSample,stagedRoutes,?_⟩⟩
    have after : beforeExpert packed cursor=beforeExpert packed (cursor+1) := by
      simp [beforeExpert,show cursor≠0 by omega]
    exact stagedOut.trans (congrArg (Cell.mk .bf16 ∘ value16) after)

theorem experts_loop (rest : Algebra Ext) (packed : Bool) (tokens cursor : Nat)
    (many : 1<tokens) (cursorFits : cursor≤128) (b : RegionName→Nat) (valid : Fits tokens b)
    (s : State Ext) (initial : ExpertInvariant packed tokens cursor s) :
    ∃ t, range (profile rest) "expert" cursor 128 1 (workBody packed tokens) s=some t ∧
      Safety.rangeSafe (profile rest) b "expert" cursor 128 1 (workBody packed tokens) s ∧
      ExpertInvariant packed tokens 128 t := by
  by_cases available : cursor<128
  · obtain ⟨next,trace,after⟩ := advance_expert rest packed tokens cursor many available b valid s initial
    obtain ⟨t,tail,safe,last⟩ := experts_loop rest packed tokens (cursor+1) many (by omega) b valid next after
    refine ⟨t,?_,?_,last⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,available,if_true,trace.ran,bind,Option.bind,tail]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,available,if_true,trace.ran]
      exact ⟨trace.safe,safe⟩
  · have finished : cursor=128 := by omega
    subst cursor
    exact ⟨s,by rw [range.eq_1]; simp,by rw [Safety.rangeSafe.eq_1]; simp,initial⟩
termination_by 128-cursor
decreasing_by omega

end
end VeriTile.Triton.FP.MoEPacked.OnN

namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 25000
set_option maxHeartbeats 13000000
attribute [local irreducible] ComputeKernel.surfaceBody

theorem full_trace (rest : Algebra Ext) (packed : Bool) (tokens : Nat) (many : 1<tokens)
    (b : RegionName→Nat) (valid : Fits tokens b) (s : State Ext) (sample : SampleMemory s.mem) :
    ∃ t, Trace (profile rest) b (splitCode packed tokens) s t ∧
      t.mem "out" 0=Cell.mk .bf16 (value16 (resultWord packed)) := by
  obtain ⟨prepared,start,axes,input,firstSample,route,firstOut⟩ :=
    moepack_prefix rest tokens (by omega) b valid s sample
  have startState : ExpertInvariant packed tokens 0 prepared :=
    ⟨⟨axes,input⟩,firstSample,route,firstOut⟩
  obtain ⟨mixed,selected,safe,mixedState⟩ := experts_loop rest packed tokens 0 many (by decide) b valid prepared startState
  have routed := Trace.rangeStmt selected safe
  have result : mixed.mem "out" 0=Cell.mk .bf16 (value16 (resultWord packed)) := mixedState.outcome
  obtain ⟨t,shared,stored⟩ :=
    shared_trace rest packed tokens (by omega) b valid mixed mixedState.axes mixedState.sample result
  exact ⟨t,(start.concat routed).concat shared,stored⟩

#axiomsClean full_trace
end
end VeriTile.Triton.FP.MoEPacked.OnN

