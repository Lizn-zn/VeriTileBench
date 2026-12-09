import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NProbability
import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NExpertMemory
import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NExpertSafety
import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NExpertValues
import bench.bug_detection.tasks.moe_router_bf16.Proofs.FP.NShared
import bench.support.FP.KernelReplay
import bench.support.FP.PortTable
import bench.support.FP.Lemmas.MoERouterBF16.NBase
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
import bench.support.FP.Lemmas.MoETopKRenorm.Source
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertStep

namespace VeriTile.Triton.FP.MoETopKRenorm.OnN
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Single (back)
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
  index : ∀ (i : Fin 16) j, j<6 → s.mem "route_index" (i.val*6+j)=Cell.mk .nat j
  probability : ∀ (i : Fin 16) (j : Fin 6),
    s.mem "route_prob" (i.val*6+j.val)=Cell.mk .bf16 (value16 (weight16 candidate))

alias append_run := VeriTile.Triton.FP.MoETopKRenorm.OnExt.append_run

alias append_safe := VeriTile.Triton.FP.MoETopKRenorm.OnExt.append_safe

/-- Output cell 0 of a token once expert 0 has contributed: the routing
weight times `unit`, rounded to bf16. -/
def outReal (candidate : Bool) : ℝ := if candidate then 177 / 512 else 11 / 32

def out16 (candidate : Bool) : Ext := Ext.fin (outReal candidate)

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single VeriTile.Bench.Nearest in
/-- The weighted expert output, rounded to bf16. -/
theorem weighted_unit (candidate : Bool) :
    nearestIn f8 (weightReal candidate * unit) = Ext.fin (outReal candidate) := by
  have two : (2 : ℝ) ^ (-9 : ℤ) = 1 / 512 := by norm_num
  cases candidate
  · have h := near8_at (-2) 176 (x := weightReal Bool.false * unit) (by norm_num) (by norm_num)
      (by norm_num [weightReal, unit]) (by norm_num [weightReal, unit])
      (by rw [show ((-2 : ℤ) - 7) = -9 by norm_num, two, abs_lt]; constructor <;> norm_num [weightReal, unit])
    rw [h, show ((-2 : ℤ) - 7) = -9 by norm_num, two]; norm_num [outReal]
  · have h := near8_at (-2) 177 (x := weightReal Bool.true * unit) (by norm_num) (by norm_num)
      (by norm_num [weightReal, unit]) (by norm_num [weightReal, unit])
      (by rw [show ((-2 : ℤ) - 7) = -9 by norm_num, two, abs_lt]; constructor <;> norm_num [weightReal, unit])
    rw [h, show ((-2 : ℤ) - 7) = -9 by norm_num, two]; norm_num [outReal]

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single VeriTile.Bench.Nearest in
theorem out_kept (candidate : Bool) : nearestIn f8 (outReal candidate) = Ext.fin (outReal candidate) := by
  cases candidate
  · exact near8 11 (-5) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [outReal])
  · exact near8 177 (-9) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num [outReal])

def expectedAfter (candidate : Bool) (slot : Nat) : Ext :=
  if slot=0 then zero16 else out16 candidate

open VeriTile.Bench.RoundedExt.Single in
theorem output_lane (rest : Algebra Ext) (candidate : Bool) (token slot : Nat)
    (s : State Ext) (sample : SampleMemory s.mem)
    (p : s.mem "route_prob" (token*6+slot)=Cell.mk .bf16 (value16 (weight16 candidate)))
    (previous : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter candidate slot))) :
    outputAfter rest s.mem token slot slot (0,0,PUnit.unit)=value16 (out16 candidate) := by
  have offset : token*2048+(0:Fin 2048).val=token*2048 := by rw [show (0:Fin 2048).val=0 by rfl,Nat.add_zero]
  unfold outputAfter
  simp only [offset,p,previous,read_word,expert_word rest s.mem sample,weight16,expectedAfter,out16]
  by_cases h : slot=0
  · simp only [h,if_true,back_mul16s,back_add16s,back_cast16,zero_add,weighted_unit,out_kept]
  · simp only [h,if_false,back_mul16s,back_add16s,back_cast16,mul_zero,add_zero,nearestIn_zero,out_kept]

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
    let readyInput : Dispatch s token slot := ⟨tokenReg,ready.shared.axes,ready.index tk slot slotInside⟩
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
      · intro i j h
        rw [frame "route_index" _ (Or.inl (by decide))]
        exact ready.index i j h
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
end VeriTile.Triton.FP.MoETopKRenorm.OnN
