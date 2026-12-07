import bench.support.FP.KernelReplay
import bench.support.FP.PortTable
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
import bench.support.FP.Rounded.Exact
import bench.support.FP.DenseTile
import VeriTile.Triton.Float.StructuralSafety
import bench.support.FP.SiluExpansion
import bench.support.FP.Lemmas.BiasAddmm.Model
import bench.support.FP.Lemmas.BiasAddmm.Words
import bench.support.FP.Lemmas.MaskFill.Model
import bench.support.FP.Lemmas.MaskFill.ReductionRows
import bench.support.FP.Lemmas.MaskFill.Words
import bench.support.FP.Lemmas.MoETopKRenorm.ExtBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtChoice
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertActivationRun
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertModel
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertValues
import bench.support.FP.Lemmas.MoETopKRenorm.ExtInputs
import bench.support.FP.Lemmas.MoETopKRenorm.ExtMatrixTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbability
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityTrace
import bench.support.FP.Lemmas.MoETopKRenorm.ExtProbabilityWords
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteLoop
import bench.support.FP.Lemmas.MoETopKRenorm.ExtRouteMemory
import bench.support.FP.Lemmas.MoETopKRenorm.ExtScore
import bench.support.FP.Lemmas.MoETopKRenorm.ExtShared
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertSafety
set_option autoImplicit false
namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6800000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


structure Bounds (b : RegionName → Nat) : Prop where
  token : 32768≤b "x"
  router : 262144≤b "router"
  gate : 167772160≤b "gate"
  up : 167772160≤b "up"
  down : 167772160≤b "down"
  sharedGate : 1048576≤b "shared_gate"
  sharedUp : 1048576≤b "shared_up"
  sharedDown : 1048576≤b "shared_down"
  output : 32768≤b "out"
  index : 96≤b "route_index"
  score : 96≤b "route_score"
  probability : 96≤b "route_prob"

structure DispatchReady (candidate : Bool) (s : State Ext) : Prop where
  shared : SharedReady s
  sample : SampleMemory s.mem
  routed : Routed s.mem 6
  probability : ∀ (i : Fin 16) (j : Fin 6),
    s.mem "route_prob" (i.val*6+j.val)=Cell.mk .bf16 (value16 (weight16 candidate))

theorem append_run (M : Algebra Ext) (a b : List ComputeStmt) (s t u : State Ext)
    (left : run M a s=some t) (right : run M b t=some u) :
    run M (a++b) s=some u := by
  rw [run_append,left]
  exact right

theorem append_safe (M : Algebra Ext) (bounds : RegionName → Nat) (a b : List ComputeStmt) (s t : State Ext)
    (left : run M a s=some t)
    (ha : Safety.traceSafeList M bounds a s) (hb : Safety.traceSafeList M bounds b t) :
    Safety.traceSafeList M bounds (a++b) s := by
  rw [Safety.traceSafeList_append]
  refine ⟨ha,?_⟩
  intro next executed
  have eq : next=t := Option.some.inj (executed.symm.trans left)
  subst next
  exact hb

/-- The value of output cell 0 of a token once expert 0 has contributed. -/
def out16 (candidate : Bool) : Ext := Ext.fin (weightReal candidate * unit)

def expectedAfter (candidate : Bool) (slot : Nat) : Ext :=
  if slot=0 then zero16 else out16 candidate

open VeriTile.Bench.RoundedExt.Exact in
theorem output_lane (rest : Algebra Ext) (candidate : Bool) (token slot : Nat)
    (s : State Ext) (sample : SampleMemory s.mem)
    (p : s.mem "route_prob" (token*6+slot)=Cell.mk .bf16 (value16 (weight16 candidate)))
    (previous : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter candidate slot))) :
    outputAfter rest s.mem token slot slot (0,0,PUnit.unit)=value16 (out16 candidate) := by
  have offset : token*2048+(0:Fin 2048).val=token*2048 := by rw [show (0:Fin 2048).val=0 by rfl,Nat.add_zero]
  unfold outputAfter
  simp only [offset,p,previous,read_word,expert_word rest s.mem sample,weight16,expectedAfter,out16]
  by_cases h : slot=0
  · simp only [h,if_true,back_mul,back_add,back_cast,zero_add]
  · simp only [h,if_false,back_mul,back_add,back_cast,mul_zero,add_zero]

end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

namespace VeriTile.Triton.FP.MoETopKRenorm.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
noncomputable section
set_option maxRecDepth 24000
set_option maxHeartbeats 6800000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


theorem preserve_x_load (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (ready : Dispatch s token slot) :
    (expertLoad rest token slot s ready).val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
  simp [expertLoad,State.setReg]

theorem preserve_x_activate (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (ready : ExpertInputs s token slot) :
    (activateExperts rest token slot s ready).val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
  simp [activateExperts,expertPointwise,expertDots,State.setReg]

theorem preserve_x_finish (rest : Algebra Ext) (token slot : Nat) (s : State Ext)
    (ready : ExpertActivated rest s token slot) :
    (finishExpert rest token slot s ready).val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
  simp [finishExpert,projectDown,writeExpert,State.setReg,State.scatter_regs]

theorem expert_step (rest : Algebra Ext) (candidate : Bool) (bounds : RegionName → Nat) (valid : Bounds bounds)
    (token slot : Nat) (tokenInside : token<16) (slotInside : slot<6) (s : State Ext)
    (ready : DispatchReady candidate s) (tokenReg : s.regs .nat [] "token"=some (fun _=>token))
    (previous : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter candidate slot))) :
    ∃ t, run (profile rest) expertCode (s.setReg "slot" .nat [] (fun _=>slot))=some t ∧
      Safety.traceSafeList (profile rest) bounds expertCode (s.setReg "slot" .nat [] (fun _=>slot)) ∧
      DispatchReady candidate t ∧ t.regs .nat [] "token"=some (fun _=>token) ∧
      t.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter candidate (slot+1))) ∧
      ∀ (r : RegionName) i, (r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) → t.mem r i=s.mem r i := by
  inline_lets =>
    let tk : Fin 16 := ⟨token,tokenInside⟩
    let sc : Fin 6 := ⟨slot,slotInside⟩
    let readyInput : Dispatch s token slot := ⟨tokenReg,ready.shared.axes,ready.routed.index tk slot slotInside⟩
    let first := expertLoad rest token slot s readyInput
    let loaded := loaded_registers rest token slot s readyInput
    let mid := activateExperts rest token slot first.val loaded
    let active := activated_registers rest token slot first.val loaded
    let last := finishExpert rest token slot mid.val active
    have same : mid.val.mem=s.mem := (activation_memory rest token slot first.val loaded).trans
      (load_memory rest token slot s readyInput)
    have frame (r : RegionName) (i : Nat) (out : r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) :
        last.val.mem r i=s.mem r i :=
      (finish_frame rest token slot mid.val active r i out).trans (congrFun (congrFun same r) i)
    have sample : SampleMemory mid.val.mem := by rw [same]; exact ready.sample
    have probability : mid.val.mem "route_prob" (token*6+slot)=Cell.mk .bf16 (value16 (weight16 candidate)) := by
      rw [same]
      exact ready.probability tk sc
    have old : mid.val.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter candidate slot)) := by
      rw [same]
      exact previous
    have saved := finish_written rest token slot mid.val active (0:Fin 2048)
    simp only [show (0:Fin 2048).val=0 by rfl,Nat.add_zero] at saved
    have result := saved.trans (congrArg (Cell.mk .bf16) (output_lane rest candidate token slot mid.val sample probability old))
    have sameX : last.val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" :=
      (preserve_x_finish rest token slot mid.val active).trans
        ((preserve_x_activate rest token slot first.val loaded).trans (preserve_x_load rest token slot s readyInput))
    have xMemory : xValues last.val.mem=xValues s.mem := by
      funext j
      unfold xValues
      rw [frame "x" _ (Or.inl (by decide))]
    have surviving : DispatchReady candidate last.val := by
      constructor
      · exact ⟨finish_axes rest token slot mid.val active,sameX.trans (ready.shared.input.trans (congrArg some xMemory.symm))⟩
      · exact preserve_sample s.mem last.val.mem ready.sample (fun r i h _ _ _=>frame r i (Or.inl h))
      · constructor
        · intro i j h
          rw [frame "route_index" _ (Or.inl (by decide))]
          exact ready.routed.index i j h
        · intro i j h
          rw [frame "route_score" _ (Or.inl (by decide))]
          exact ready.routed.score i j h
      · intro i j
        rw [frame "route_prob" _ (Or.inl (by decide))]
        exact ready.probability i j
    refine ⟨last.val,?_,?_,surviving,finish_token rest token slot mid.val active,?_,frame⟩
    · rw [expert_split]
      exact append_run _ _ _ _ _ _ first.property (append_run _ _ _ _ _ _ mid.property last.property)
    · rw [expert_split]
      refine append_safe _ _ _ _ _ _ first.property (expert_load_safe rest token slot tokenInside slotInside bounds
        valid.index valid.probability valid.token valid.gate valid.up s readyInput) ?_
      exact append_safe _ _ _ _ _ _ mid.property (expert_activation_safe rest token slot bounds first.val loaded)
        (expert_finish_safe rest token slot tokenInside slotInside bounds valid.down valid.output mid.val active)
    · have nonzero : slot+1≠0 := Nat.succ_ne_zero slot
      simpa only [expectedAfter,nonzero,if_false] using result


end
end VeriTile.Triton.FP.MoETopKRenorm.OnExt

