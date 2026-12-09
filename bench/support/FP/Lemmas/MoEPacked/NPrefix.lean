import bench.support.FP.KernelReplay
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
import bench.support.FP.Lemmas.MoEPacked.NChoice
import bench.support.FP.Lemmas.MoEPacked.NInputs
import bench.support.FP.Lemmas.MoEPacked.NPackStore
import bench.support.FP.Lemmas.MoEPacked.NProbability
import bench.support.FP.Lemmas.MoEPacked.NProbabilityWords
import bench.support.FP.Lemmas.MoEPacked.NRouteExecution
import bench.support.FP.Lemmas.MoEPacked.NRouteLoop
import bench.support.FP.Lemmas.MoEPacked.NRouteMemory
import bench.support.FP.Lemmas.MoEPacked.NScore
import bench.support.FP.Lemmas.MoEPacked.NScoreWords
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
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile)
open VeriTile.Triton.FP.StableTopKScratch (Trace)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 22000
set_option maxHeartbeats 8500000

structure Fits (tokens : Nat) (b : RegionName→Nat) : Prop where
  input : tokens*2048≤b "x"
  router : 262144≤b "router"
  gate : 167772160≤b "gate"
  up : 167772160≤b "up"
  down : 167772160≤b "down"
  sharedGate : 1048576≤b "shared_gate"
  sharedUp : 1048576≤b "shared_up"
  sharedDown : 1048576≤b "shared_down"
  out : tokens*2048≤b "out"
  index : tokens*6≤b "route_index"
  score : tokens*6≤b "route_score"
  probability : tokens*6≤b "route_prob"
  packedIndex : tokens≤b "packed_token"
  packedWeight : tokens≤b "packed_weight"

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
set_option maxRecDepth 22000
set_option maxHeartbeats 8500000

theorem moepack_prefix (rest : Algebra Ext) (tokens : Nat) (nonempty : 0<tokens)
    (b : RegionName→Nat) (bound : Fits tokens b) (s : State Ext) (original : SampleMemory s.mem) :
    ∃ t, Trace (profile rest) b (prefixCode tokens) s t ∧ Axes tokens t ∧
      t.regs .bf16 [tokens,2048] "x"=some (xValues tokens t.mem) ∧ SampleMemory t.mem ∧ RouteCells tokens (value32 routeWeight) t.mem ∧
      t.mem "out" 0=Cell.mk .bf16 (value16 zero16) := by
  inline_lets =>
    let M := profile rest
    let setup := setupStage M tokens s
    have first : Trace M b (setupCode tokens) s setup.val :=
      ⟨setup.property,setup_safe M tokens b s⟩
    have axes := setup_axes M tokens s
    have typed : SampleMemory setup.val.mem := by rw [setup_memory]; exact original
    let score := scoreStage rest tokens setup.val axes
    have second : Trace M b (scoreCode tokens) setup.val score.val :=
      ⟨score.property,score_safe rest tokens b bound.input bound.router setup.val axes⟩
    have unchanged : SampleMemory score.val.mem := by rw [score_memory]; exact typed
    have ready := score_registers rest tokens setup.val axes
    rw [initial_scores rest tokens setup.val.mem typed] at ready
    obtain ⟨routed,ran,safe,after,routes,sample⟩ :=
      run_routing tokens rest b bound.index bound.score score.val ready unchanged
    have third : Trace M b [routingStmt tokens] score.val routed := ⟨ran,safe⟩
    let finish := probabilityState M tokens routed
    have fourth : Trace M b (probabilityCode tokens) routed finish :=
      ⟨probability_run M tokens routed after.axes, probability_safe M tokens b
        bound.score bound.probability bound.out routed after.axes⟩
    have fourthAxes := probability_axes M tokens routed after.axes
    refine ⟨finish,?_,fourthAxes,?_,?_,?_,?_⟩
    · rw [prefix_parts]
      exact ((first.concat second).concat third).concat fourth
    · have observed : xValues tokens finish.mem=xValues tokens routed.mem := by
        funext i
        exact congrArg (Cell.read .bf16) (probability_frame M tokens routed "x"
          (i.1.val*2048+i.2.1.val) (by decide) (by decide))
      rw [observed]
      simpa [finish,probabilityState,weightRegs,MoETopKRenorm.OnN.matrixScatter,State.scatter_regs,State.setReg] using after.x
    · apply preserve_inputs routed.mem _ sample
      intro r i present
      have untouched : r≠"out" ∧ r≠"route_prob" := by
        simp [inputRegions] at present
        rcases present with h|h|h|h|h|h|h|h <;> subst r <;> decide
      exact probability_frame M tokens routed r i untouched.1 untouched.2
    · constructor
      · intro row hr slot hs
        rw [probability_frame M tokens routed "route_index" _ (by decide) (by decide)]
        exact routes.index ⟨row,hr⟩ slot hs
      · intro row hr slot hs
        exact probability_written rest tokens routed routes ⟨row,hr⟩ ⟨slot,hs⟩
    · have written := probability_zero_written rest tokens routed (⟨0,nonempty⟩ : Fin tokens) (0:Fin 2048)
      exact written

#axiomsClean moepack_prefix
end
end VeriTile.Triton.FP.MoEPacked.OnN

