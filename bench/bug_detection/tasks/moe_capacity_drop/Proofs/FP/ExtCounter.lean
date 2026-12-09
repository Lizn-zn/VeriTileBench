import bench.bug_detection.tasks.moe_capacity_drop.Proofs.FP.Source
import bench.support.FP.KernelReplay
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtSourceGraph

namespace VeriTile.Triton.FP.MoECapacityDrop.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Bench.BugDetection.moe_capacity_drop
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 16500
set_option maxHeartbeats 6600000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def seen (slot limit : Nat) : Nat :=
  (List.range limit).countP (fun p=>decide (p%6=slot))

theorem seen_succ (slot cur : Nat) :
    seen slot (cur+1)=seen slot cur+(if cur%6=slot then 1 else 0) := by
  by_cases h : cur%6=slot <;> simp [seen,List.range_succ,List.countP_append,h]

theorem seen_at_token (token slot : Nat) (slotInside : slot<6) :
    (seen slot (token*6+slot)<1) ↔ token=0 := by
  constructor
  · intro h
    by_contra nonzero
    have inRange : slot∈List.range (token*6+slot) := List.mem_range.mpr (by omega)
    have zero : seen slot (token*6+slot)=0 := by omega
    unfold seen at zero
    have excluded := List.countP_eq_zero.mp zero slot inRange
    simpa [Nat.mod_eq_of_lt slotInside] using excluded
  · rintro rfl
    have zero : seen slot slot=0 := by
      unfold seen
      apply List.countP_eq_zero.mpr
      intro j present
      have lt := List.mem_range.mp present
      simp [Nat.mod_eq_of_lt (lt_trans lt slotInside),Nat.ne_of_lt lt]
    simp [zero]

theorem at_prior (s : State Ext) (routes : Routed s.mem 6) (p : Nat) (inside : p<96) :
    s.mem "route_index" p=Cell.mk .nat (p%6) := by
  inline_lets =>
    let row : Fin 16 := ⟨p/6,by omega⟩
    have addr : row.val*6+p%6=p := by dsimp [row]; omega
    have got := routes.index row (p%6) (by omega)
    simpa only [addr] using got

def counted (s : State Ext) (slot p : Nat) : State Ext :=
  let seeded := s.setReg "prior" .nat [] (fun _=>p)
  let readback := seeded.setReg "prev" .nat [] (fun _=>p%6)
  readback.setReg "used" .nat [] (fun _=>seen slot (p+1))

theorem count_run (M : Algebra Ext) (s : State Ext) (slot p : Nat)
    (inRange : p<96) (routes : Routed s.mem 6)
    (expert : s.regs .nat [] "expert"=some (fun _=>slot))
    (used : s.regs .nat [] "used"=some (fun _=>seen slot p)) :
    run M counterBody (s.setReg "prior" .nat [] (fun _=>p))=some (counted s slot p) := by
  simp [counterBody,counterCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,
    Broadcast.leftIndex,Broadcast.rightIndex,read_word,expert,used,at_prior s routes p inRange,counted,numericEq,seen_succ] <;>
    rfl

theorem count_safe (M : Algebra Ext) (s : State Ext) (slot p : Nat)
    (inRange : p<96) (b : RegionName → Nat) (bound : 96≤b "route_index") (routes : Routed s.mem 6)
    (expert : s.regs .nat [] "expert"=some (fun _=>slot))
    (used : s.regs .nat [] "used"=some (fun _=>seen slot p)) :
    Safety.traceSafeList M b counterBody (s.setReg "prior" .nat [] (fun _=>p)) := by
  simpa [counterBody,counterCode,slots,tokens,candidateExperts,emptyLoop,candidateCode,Kernels.candidate,
    ComputeKernel.surfaceBody,Safety.traceSafeList,Safety.stepSafe,Safety.safeExpr,Safety.safeCompute,Safety.safeOp.eq_def,
    Safety.safeAddress,Safety.safeMask,Safety.addressSafe,Safety.maskActive,run,step,evalExpr,evalComputeOp,
    evalOp_unfold,Option.bind,State.setReg,numeric,bop,Region.cast,Broadcast.leftIndex,Broadcast.rightIndex,
    read_word,expert,used,at_prior s routes p inRange,numericEq] using Nat.lt_of_lt_of_le inRange bound

theorem counter_range (M : Algebra Ext) (b : RegionName → Nat) (bound : 96≤b "route_index")
    (slot p stop : Nat) (ordered : p ≤ stop) (ending : stop≤96) (s : State Ext) (routes : Routed s.mem 6)
    (expert : s.regs .nat [] "expert"=some (fun _=>slot))
    (used : s.regs .nat [] "used"=some (fun _=>seen slot p)) :
    ∃ t, range M "prior" p stop 1 counterBody s=some t ∧
      Safety.rangeSafe M b "prior" p stop 1 counterBody s ∧
      t.mem=s.mem ∧ t.regs .nat [] "used"=some (fun _=>seen slot stop) ∧
      ∀ d shape n, n≠"prior" → n≠"prev" → n≠"used" → t.regs d shape n=s.regs d shape n := by
  by_cases more : p<stop
  · have inside : p<96 := by omega
    let stepState := counted s slot p
    have step := count_run M s slot p inside routes expert used
    have before : stepState.mem=s.mem := rfl
    have expertKept : stepState.regs .nat [] "expert"=some (fun _=>slot) := by
      simpa [stepState,counted,State.setReg] using expert
    have usedNext : stepState.regs .nat [] "used"=some (fun _=>seen slot (p+1)) := rfl
    obtain ⟨t,ran,safe,mem,word,regs⟩ := counter_range M b bound slot (p+1) stop (by omega) ending
      stepState (before.symm ▸ routes) expertKept usedNext
    refine ⟨t,?_,?_,mem.trans before,word,?_⟩
    · rw [range.eq_1]
      have direct : run M counterBody (s.setReg "prior" .nat [] (fun _=>p))=some stepState := step
      simp only [Nat.one_ne_zero,if_false,more,if_true,bind,Option.bind,direct,ran]
    · rw [Safety.rangeSafe.eq_1]
      have direct : run M counterBody (s.setReg "prior" .nat [] (fun _=>p))=some stepState := step
      simp only [Nat.one_ne_zero,if_false,more,if_true,direct]
      exact ⟨count_safe M s slot p inside b bound routes expert used,safe⟩
    · intro d shape n hp hv hu
      exact (regs d shape n hp hv hu).trans (by simp [stepState,counted,State.setReg,hp,hv,hu])
  · have same : p=stop := by omega
    subst p
    refine ⟨s,?_,?_,rfl,used,fun _ _ _ _ _ _=>rfl⟩
    · rw [range.eq_1]
      simp
    · rw [Safety.rangeSafe.eq_1]
      simp
termination_by stop-p
decreasing_by omega


end
end VeriTile.Triton.FP.MoECapacityDrop.OnExt
