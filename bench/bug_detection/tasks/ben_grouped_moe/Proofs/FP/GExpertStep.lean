import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GProbability
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GExpertMemory
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GExpertSafety
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GExpertValues
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GShared
import bench.support.FP.KernelReplay
import bench.support.FP.PortTable
import bench.bug_detection.tasks.ben_grouped_moe.Proofs.FP.GBase
import bench.support.FP.Lemmas.MoETopKRenorm.ExtExpertStep

namespace VeriTile.Triton.FP.GroupedMoE.OnG
open VeriTile.Triton.FP.MoETopKRenorm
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

structure DispatchReady (s : State Ext) : Prop where
  shared : SharedReady s
  sample : SampleMemory s.mem
  index : ∀ (i : Fin 16) j, j<6 → s.mem "route_index" (i.val*6+j)=Cell.mk .nat (pick j)
  probability : ∀ (i : Fin 16) (j : Fin 6),
    s.mem "route_prob" (i.val*6+j.val)=Cell.mk .bf16 (value16 (weight16 j.val))

alias append_run := VeriTile.Triton.FP.MoETopKRenorm.OnExt.append_run

alias append_safe := VeriTile.Triton.FP.MoETopKRenorm.OnExt.append_safe

/-- The weighted contribution of a slot, rounded to bf16: `1` for expert 5,
`2^-8` for experts 0 and 1, `0` for the others. -/
def contribution (slot : Nat) : ℝ := if slot = 0 then 1 else if slot < 3 then 1 / 256 else 0

/-- Output cell 0 of a token after `slot` slots. -/
def outReal : ℝ := 1

def out16 : Ext := Ext.fin outReal

def expectedReal (slot : Nat) : ℝ := if slot = 0 then 0 else 1

def expectedAfter (slot : Nat) : Ext := Ext.fin (expectedReal slot)

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single VeriTile.Bench.Nearest in
theorem weighted_value (slot : Nat) (inside : slot < 6) :
    nearestIn f8 (weightReal slot * yReal (pick slot)) = Ext.fin (contribution slot) := by
  by_cases z : slot = 0
  · subst slot
    have two : (2 : ℝ) ^ ((-1 : ℤ) - 7) = 1 / 256 := by norm_num
    have h := near8_at (-1) 256 (x := weightReal 0 * yReal (pick 0)) (by norm_num) (by norm_num)
      (by norm_num [weightReal, yReal, pick]) (by norm_num [weightReal, yReal, pick])
      (by rw [two, abs_lt]; constructor <;> norm_num [weightReal, yReal, pick])
    rw [h, two]; norm_num [contribution]
  · by_cases low : slot < 3
    · have p : pick slot < 2 := by simp [pick, z]; omega
      have y : yReal (pick slot) = 79 / 8192 := by simp [yReal, p, show pick slot ≠ 5 by omega]
      have w : weightReal slot = 207 / 512 := by simp [weightReal, z]
      have two : (2 : ℝ) ^ ((-9 : ℤ) - 7) = 1 / 65536 := by norm_num
      have h := near8_at (-9) 256 (x := weightReal slot * yReal (pick slot)) (by norm_num) (by norm_num)
        (by rw [w, y]; norm_num) (by rw [w, y]; norm_num)
        (by rw [w, y, two, abs_lt]; constructor <;> norm_num)
      rw [h, two]; norm_num [contribution, z, low]
    · have p1 : 2 ≤ pick slot := by simp [pick, z]; omega
      have p2 : pick slot ≠ 5 := by simp [pick, z]; omega
      have y : yReal (pick slot) = 0 := by simp [yReal, p2, show ¬ pick slot < 2 by omega]
      rw [y, mul_zero, nearestIn_zero]; simp [contribution, z, low]

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single VeriTile.Bench.Nearest in
theorem contribution_kept (slot : Nat) : nearestIn f8 (contribution slot) = Ext.fin (contribution slot) := by
  unfold contribution
  split_ifs
  · exact one8
  · exact near8 1 (-8) (by norm_num) (by norm_num) (by norm_num) _ (by norm_num)
  · exact nearestIn_zero _

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single VeriTile.Bench.Nearest in
theorem expected_kept (slot : Nat) : nearestIn f8 (expectedReal slot) = Ext.fin (expectedReal slot) := by
  unfold expectedReal
  split_ifs
  · exact nearestIn_zero _
  · exact one8

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single VeriTile.Bench.Nearest in
/-- Adding a slot's contribution: `0 + 1 = 1`, then `1 + 2^-8` is a tie that
rounds to the even `1`, then `1 + 0 = 1`. -/
theorem accumulate (slot : Nat) :
    nearestIn f8 (expectedReal slot + contribution slot) = Ext.fin (expectedReal (slot+1)) := by
  have next : expectedReal (slot+1) = 1 := by simp [expectedReal]
  rw [next]
  by_cases z : slot = 0
  · simp [expectedReal, contribution, z, one8]
  · by_cases low : slot < 3
    · have v : expectedReal slot + contribution slot = 257 / 256 := by
        simp [expectedReal, contribution, z, low]; norm_num
      rw [v]
      have two : (2 : ℝ) ^ ((0 : ℤ) - 7) = 1 / 128 := by norm_num
      have h := near8_even 0 128 (x := 257 / 256) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
        (by rw [two]; norm_num [abs_eq]) (by decide)
      rw [h, two]; norm_num
    · simp [expectedReal, contribution, z, low, one8]

open VeriTile.Bench.RoundedExt VeriTile.Bench.RoundedExt.Single VeriTile.Bench.Nearest in
theorem out_kept : nearestIn f8 outReal = Ext.fin outReal := one8

open VeriTile.Bench.RoundedExt.Single in
theorem output_lane (rest : Algebra Ext) (token slot : Nat) (inside : slot < 6)
    (s : State Ext) (sample : SampleMemory s.mem)
    (p : s.mem "route_prob" (token*6+slot)=Cell.mk .bf16 (value16 (weight16 slot)))
    (previous : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter slot))) :
    outputAfter rest s.mem token (pick slot) slot (0,0,PUnit.unit)=value16 (expectedAfter (slot+1)) := by
  have offset : token*2048+(0:Fin 2048).val=token*2048 := by rw [show (0:Fin 2048).val=0 by rfl,Nat.add_zero]
  unfold outputAfter
  simp only [offset,p,previous,read_word,expert_word rest s.mem sample,weight16,expectedAfter]
  rw [back_mul16s, weighted_value slot inside, back_cast16, contribution_kept, back_add16s, accumulate,
    back_cast16, expected_kept]

theorem preserve_x_load (rest : Algebra Ext) (token slot expert : Nat) (s : State Ext)
    (ready : Dispatch s token slot expert) :
    (expertLoad rest token slot expert s ready).val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
  simp [expertLoad,State.setReg]

theorem preserve_x_activate (rest : Algebra Ext) (token slot expert : Nat) (s : State Ext)
    (ready : ExpertInputs s token slot expert) :
    (activateExperts rest token slot expert s ready).val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
  simp [activateExperts,expertPointwise,expertDots,State.setReg]

theorem preserve_x_finish (rest : Algebra Ext) (token slot expert : Nat) (s : State Ext)
    (ready : ExpertActivated rest s token slot expert) :
    (finishExpert rest token slot expert s ready).val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" := by
  simp [finishExpert,projectDown,writeExpert,State.setReg,State.scatter_regs]

theorem expert_step (rest : Algebra Ext) (bounds : RegionName → Nat) (valid : Bounds bounds)
    (token slot : Nat) (tokenInside : token<16) (slotInside : slot<6) (s : State Ext)
    (ready : DispatchReady s) (tokenReg : s.regs .nat [] "token"=some (fun _=>token))
    (previous : s.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter slot))) :
    ∃ t, run (profile rest) expertCode (s.setReg "slot" .nat [] (fun _=>slot))=some t ∧
      Safety.traceSafeList (profile rest) bounds expertCode (s.setReg "slot" .nat [] (fun _=>slot)) ∧
      DispatchReady t ∧ t.regs .nat [] "token"=some (fun _=>token) ∧
      t.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter (slot+1))) ∧
      ∀ (r : RegionName) i, (r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) → t.mem r i=s.mem r i := by
  have pickInside : pick slot < 6 := by unfold pick; split <;> omega
  inline_lets =>
    let tk : Fin 16 := ⟨token,tokenInside⟩
    let sc : Fin 6 := ⟨slot,slotInside⟩
    let readyInput : Dispatch s token slot (pick slot) := ⟨tokenReg,ready.shared.axes,ready.index tk slot slotInside⟩
    let first := expertLoad rest token slot (pick slot) s readyInput
    let loaded := loaded_registers rest token slot (pick slot) s readyInput
    let mid := activateExperts rest token slot (pick slot) first.val loaded
    let active := activated_registers rest token slot (pick slot) first.val loaded
    let last := finishExpert rest token slot (pick slot) mid.val active
    have same : mid.val.mem=s.mem := (activation_memory rest token slot (pick slot) first.val loaded).trans
      (load_memory rest token slot (pick slot) s readyInput)
    have frame (r : RegionName) (i : Nat) (out : r≠"out" ∨ ∀ j : Fin 2048, i≠token*2048+j.val) :
        last.val.mem r i=s.mem r i :=
      (finish_frame rest token slot (pick slot) mid.val active r i out).trans (congrFun (congrFun same r) i)
    have sample : SampleMemory mid.val.mem := by rw [same]; exact ready.sample
    have probability : mid.val.mem "route_prob" (token*6+slot)=Cell.mk .bf16 (value16 (weight16 slot)) := by
      rw [same]
      exact ready.probability tk sc
    have old : mid.val.mem "out" (token*2048)=Cell.mk .bf16 (value16 (expectedAfter slot)) := by
      rw [same]
      exact previous
    have saved := finish_written rest token slot (pick slot) mid.val active (0:Fin 2048)
    simp only [show (0:Fin 2048).val=0 by rfl,Nat.add_zero] at saved
    have result := saved.trans (congrArg (Cell.mk .bf16) (output_lane rest token slot slotInside mid.val sample probability old))
    have sameX : last.val.regs .bf16 [16,2048] "x"=s.regs .bf16 [16,2048] "x" :=
      (preserve_x_finish rest token slot (pick slot) mid.val active).trans
        ((preserve_x_activate rest token slot (pick slot) first.val loaded).trans (preserve_x_load rest token slot (pick slot) s readyInput))
    have xMemory : xValues last.val.mem=xValues s.mem := by
      funext j
      unfold xValues
      rw [frame "x" _ (Or.inl (by decide))]
    have surviving : DispatchReady last.val := by
      constructor
      · exact ⟨finish_axes rest token slot (pick slot) mid.val active,sameX.trans (ready.shared.input.trans (congrArg some xMemory.symm))⟩
      · exact preserve_sample s.mem last.val.mem ready.sample (fun r i h _ _ _=>frame r i (Or.inl h))
      · intro i j h
        rw [frame "route_index" _ (Or.inl (by decide))]
        exact ready.index i j h
      · intro i j
        rw [frame "route_prob" _ (Or.inl (by decide))]
        exact ready.probability i j
    refine ⟨last.val,?_,?_,surviving,finish_token rest token slot (pick slot) mid.val active,?_,frame⟩
    · rw [expert_split]
      exact append_run _ _ _ _ _ _ first.property (append_run _ _ _ _ _ _ mid.property last.property)
    · rw [expert_split]
      refine append_safe _ _ _ _ _ _ first.property (expert_load_safe rest token slot (pick slot) tokenInside slotInside pickInside bounds
        valid.index valid.probability valid.token valid.gate valid.up s readyInput) ?_
      exact append_safe _ _ _ _ _ _ mid.property (expert_activation_safe rest token slot (pick slot) bounds first.val loaded)
        (expert_finish_safe rest token slot (pick slot) tokenInside slotInside pickInside bounds valid.down valid.output mid.val active)
    · exact result


end
end VeriTile.Triton.FP.GroupedMoE.OnG
