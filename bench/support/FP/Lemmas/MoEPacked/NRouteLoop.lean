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
import bench.support.FP.Lemmas.MoEPacked.NRouteExecution
import bench.support.FP.Lemmas.MoEPacked.NRouteMemory
import bench.support.FP.Lemmas.MoEPacked.NScore
import bench.support.FP.Lemmas.MoEPacked.NWords
import bench.support.FP.Lemmas.MoEPacked.PrefixSource
import bench.support.FP.Lemmas.MoERouterBF16.NBase
import bench.support.FP.Lemmas.MoERouterBF16.NChoice
import bench.support.FP.Lemmas.MoERouterBF16.NExpertModel
import bench.support.FP.Lemmas.MoERouterBF16.NExpertValues
import bench.support.FP.Lemmas.MoERouterBF16.NInputs
import bench.support.FP.Lemmas.MoERouterBF16.NScalar
import bench.support.FP.Lemmas.MoERouterBF16.NScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoEPacked.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile value16 value32 zero16 one16 zero32 one32 half32 inf32 p32)
open VeriTile.Triton.FP.MoETopKRenorm.OnN (profile)
noncomputable section
set_option linter.unusedVariables false
set_option maxRecDepth 20000
set_option maxHeartbeats 6200000
set_option linter.unusedSimpArgs false

theorem routing_loop (tokens : Nat) (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hindex : tokens*6≤bounds "route_index") (hscore : tokens*6≤bounds "route_score")
    (slot : Nat) (limit : slot≤6) (s : State Ext)
    (ready : RoutingRegisters tokens s (remainingWords tokens slot)) (done : Routed tokens s.mem slot) (sample : SampleMemory s.mem) :
    ∃ t, range (profile rest) "slot" slot 6 1 (routingCode tokens) s=some t ∧
      Safety.rangeSafe (profile rest) bounds "slot" slot 6 1 (routingCode tokens) s ∧
      RoutingRegisters tokens t (remainingWords tokens 6) ∧ Routed tokens t.mem 6 ∧ SampleMemory t.mem := by
  by_cases inside : slot<6
  · let step := routeStep tokens rest slot inside s ready
    have next := route_registers tokens rest slot inside s ready
    have more := route_preserved tokens rest slot inside s ready done
    have source : SampleMemory step.val.mem := preserve_inputs s.mem step.val.mem sample (by
      intro r i hr
      have off : r≠"route_index" ∧ r≠"route_score" := by
        simp [inputRegions] at hr
        rcases hr with h|h|h|h|h|h|h|h <;> subst r <;> decide
      exact route_frame tokens rest slot inside s ready r i (Or.inl off))
    obtain ⟨t,executed,safe,regs,routed,inputs⟩ := routing_loop tokens rest bounds hindex hscore
      (slot+1) (by omega) step.val next more source
    refine ⟨t,?_,?_,regs,routed,inputs⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,step.property,bind,Option.bind,executed]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,step.property]
      exact ⟨route_safe tokens rest bounds hindex hscore slot inside s ready,safe⟩
  · have same : slot=6 := by omega
    subst slot
    refine ⟨s,?_,?_,ready,done,sample⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 6-slot
decreasing_by omega

theorem routed_empty (tokens : Nat) (mem : RegionName → Nat → Cell Ext) : Routed tokens mem 0 :=
  ⟨fun _ _ h=>False.elim (Nat.not_lt_zero _ h),fun _ _ h=>False.elim (Nat.not_lt_zero _ h)⟩

theorem run_routing (tokens : Nat) (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hindex : tokens*6≤bounds "route_index") (hscore : tokens*6≤bounds "route_score")
    (s : State Ext) (ready : RoutingRegisters tokens s (remainingWords tokens 0)) (sample : SampleMemory s.mem) :
    ∃ t, run (profile rest) [routingStmt tokens] s=some t ∧ Safety.traceSafeList (profile rest) bounds [routingStmt tokens] s ∧
      RoutingRegisters tokens t (remainingWords tokens 6) ∧ Routed tokens t.mem 6 ∧ SampleMemory t.mem := by
  obtain ⟨t,executed,safe,registers,routed,inputs⟩ := routing_loop tokens rest bounds hindex hscore
    0 (by decide) s ready (routed_empty tokens s.mem) sample
  refine ⟨t,?_,?_,registers,routed,inputs⟩
  · rw [routing_stmt]
    simp only [run,step,evalOp_unfold,bind,Option.bind,executed]
  · rw [routing_stmt,Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
    · intro _ _
      simp [Safety.traceSafeList]

#axiomsClean run_routing
end
end VeriTile.Triton.FP.MoEPacked.OnN

