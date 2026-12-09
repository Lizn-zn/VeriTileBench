import VeriTile.Triton.Memory.LogicalScheduledKernelIO
import VeriTile.Triton.Float.Erasure
import VeriTile.Triton.Float.ProgramIO
import Mathlib.Logic.Equiv.Fin.Basic
import Mathlib.Tactic.FinCases
import VeriTile.Triton.DSL
import bench.support.FP.Lemmas.Muon.SyrkGram
import VeriTile.Meta.Disprove
import VeriTile.Triton.Float.ExponentialExact
import VeriTile.Triton.Float.MaximumExact
import bench.support.FP.PortTable
import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import bench.support.FP.KernelReplay
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.SiluExpansion
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtChoice
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore
import bench.support.FP.Lemmas.MoETopKRenorm.Source
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 6200000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


theorem routed_empty (mem : RegionName → Nat → Cell Ext) : Routed mem 0 :=
  ⟨fun _ _ h=>False.elim (Nat.not_lt_zero _ h),fun _ _ h=>False.elim (Nat.not_lt_zero _ h)⟩

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 20000
set_option maxHeartbeats 6200000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


theorem routing_loop (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hindex : 96≤bounds "route_index") (hscore : 96≤bounds "route_score")
    (slot : Nat) (limit : slot≤6) (s : State Ext)
    (ready : RoutingRegisters s (remainingWords slot)) (done : Routed s.mem slot) (sample : SampleMemory s.mem) :
    ∃ t, range (profile rest) "slot" slot 6 1 routingCode s=some t ∧
      Safety.rangeSafe (profile rest) bounds "slot" slot 6 1 routingCode s ∧
      RoutingRegisters t (remainingWords 6) ∧ Routed t.mem 6 ∧ SampleMemory t.mem := by
  by_cases inside : slot<6
  · let step := routeStep rest slot inside s ready
    have next := route_registers rest slot inside s ready
    have more := route_preserved rest slot inside s ready done
    have source : SampleMemory step.val.mem := preserve_sample s.mem step.val.mem sample (fun r i _ hi hs _ =>
        route_frame rest slot inside s ready r i (Or.inl ⟨hi,hs⟩))
    obtain ⟨t,executed,safe,regs,routed,inputs⟩ := routing_loop rest bounds hindex hscore
      (slot+1) (by omega) step.val next more source
    refine ⟨t,?_,?_,regs,routed,inputs⟩
    · rw [range.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,step.property,bind,Option.bind,executed]
    · rw [Safety.rangeSafe.eq_1]
      simp only [Nat.one_ne_zero,if_false,inside,if_true,step.property]
      exact ⟨route_safe rest bounds hindex hscore slot inside s ready,safe⟩
  · have same : slot=6 := by omega
    subst slot
    refine ⟨s,?_,?_,ready,done,sample⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by 6-slot
decreasing_by omega

theorem run_routing (rest : Algebra Ext) (bounds : RegionName → Nat)
    (hindex : 96≤bounds "route_index") (hscore : 96≤bounds "route_score")
    (s : State Ext) (ready : RoutingRegisters s (remainingWords 0)) (sample : SampleMemory s.mem) :
    ∃ t, run (profile rest) [routingStmt] s=some t ∧ Safety.traceSafeList (profile rest) bounds [routingStmt] s ∧
      RoutingRegisters t (remainingWords 6) ∧ Routed t.mem 6 ∧ SampleMemory t.mem := by
  obtain ⟨t,executed,safe,registers,routed,inputs⟩ := routing_loop rest bounds hindex hscore
    0 (by decide) s ready (routed_empty s.mem) sample
  refine ⟨t,?_,?_,registers,routed,inputs⟩
  · rw [routing_stmt]
    simp only [run,step,evalOp_unfold,bind,Option.bind,executed]
  · rw [routing_stmt,Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simpa [Safety.stepSafe,evalOp_unfold,Safety.safeOp.eq_def] using safe
    · intro _ _
      simp [Safety.traceSafeList]


end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

