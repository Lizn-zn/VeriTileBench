import bench.bug_detection.tasks.moe_capacity_drop.Proofs.FP.ExtCounter
import bench.support.FP.Lemmas.MoEProbabilitiesOnInput.ExtSourceGraph

namespace VeriTile.Triton.FP.MoECapacityDrop.OnExt
open VeriTile Triton FP.Structural
open VeriTile.Bench.RoundedExt (Ext)
open VeriTile.Bench.RoundedExt.Exact (back)
open VeriTile.Triton.FP.MoETopKRenorm (source program setupCode scoreCode emptyLoop routingStmt routingCode probabilityCode expertStmt tokenCode expertCode sharedCode routing_stmt token_code expert_stmt program_code)
open VeriTile.Triton.FP.MoETopKRenorm.OnExt
noncomputable section
set_option maxRecDepth 18500
set_option maxHeartbeats 7200000
set_option linter.unusedSimpArgs false
set_option linter.unusedVariables false


def limitExpr : Op .nat [] :=
  .add .nat .nil (.mul .nat .nil (.ref .nat [] "token") (.constNat 6)) (.ref .nat [] "slot")

def initCounter : ComputeStmt := .assign .nat [] "used" (.alg (.constNat 0))

def calculate : ComputeStmt := .forRangeDyn "prior" (.constNat 0) limitExpr (.constNat 1) counterBody

def applyFlag : ComputeStmt := .assign .bool [] "active"
  (.alg (.lt .nat .nil (.ref .nat [] "used") (.constNat 1)))

theorem counter_code : counterCode=[initCounter,calculate,applyFlag] := rfl

def seededCounter (s : State Ext) : State Ext := s.setReg "used" .nat [] (fun _=>0)

theorem counter_stage (M : Algebra Ext) (b : RegionName → Nat) (bound : 96≤b "route_index")
    (s : State Ext) (token slot : Nat) (tokenInside : token<16) (slotInside : slot<6)
    (routes : Routed s.mem 6)
    (ht : s.regs .nat [] "token"=some (fun _=>token))
    (hs : s.regs .nat [] "slot"=some (fun _=>slot))
    (he : s.regs .nat [] "expert"=some (fun _=>slot)) :
    ∃ t, run M counterCode s=some t ∧ Safety.traceSafeList M b counterCode s ∧ t.mem=s.mem ∧
      t.regs .bool [] "active"=some (fun _=>decide (token=0)) ∧
      ∀ d shape n, n≠"prior" → n≠"prev" → n≠"used" → n≠"active" → t.regs d shape n=s.regs d shape n := by
  let start := seededCounter s
  have expert : start.regs .nat [] "expert"=some (fun _=>slot) := by simp [start,seededCounter,State.setReg,he]
  have used : start.regs .nat [] "used"=some (fun _=>seen slot 0) := rfl
  obtain ⟨mid,ran,safe,mem,tally,regs⟩ :=
    counter_range M b bound slot 0 (token*6+slot) (by omega) (by omega) start routes expert used
  have tokenReg : start.regs .nat [] "token"=some (fun _=>token) := by simp [start,seededCounter,State.setReg,ht]
  have slotReg : start.regs .nat [] "slot"=some (fun _=>slot) := by simp [start,seededCounter,State.setReg,hs]
  have flag : decide (seen slot (token*6+slot)<1)=decide (token=0) := by
    by_cases zero : token=0
    · exact (decide_eq_true ((seen_at_token token slot slotInside).mpr zero)).trans (decide_eq_true zero).symm
    · have no : ¬seen slot (token*6+slot)<1 := fun h=>zero ((seen_at_token token slot slotInside).mp h)
      simp only [zero,no,decide_false]
  have tile : bop (fun (a b : Nat)=>decide (a<b)) (.nil : Broadcast [] [] [])
      (fun _=>seen slot (token*6+slot)) (fun _=>1)=(fun _=>decide (token=0)) := by
    funext i
    cases i
    exact flag
  let final := mid.setReg "active" .bool [] (fun _=>decide (token=0))
  have initStep : step M initCounter s=some start := by
    simp [initCounter,step,evalExpr,evalOp_unfold,seededCounter,start,Option.bind]
  have loopStep : step M calculate start=some mid := by
    simpa [calculate,limitExpr,step,evalOp_unfold,Option.bind,numeric,bop,Broadcast.leftIndex,Broadcast.rightIndex,
      tokenReg,slotReg] using ran
  refine ⟨final,?_,?_,mem,rfl,?_⟩
  · have lastStep : step M applyFlag mid=some final := by
      simp [applyFlag,step,evalExpr,evalOp_unfold,Option.bind,numericLt,natLt,bop,
        Broadcast.leftIndex,Broadcast.rightIndex,tally,tile,final] <;> rfl
    simp [counter_code,run,initStep,loopStep,lastStep,Option.bind]
  · have loopSafe : Safety.stepSafe M b calculate start := by
      simpa [calculate,limitExpr,Safety.stepSafe,Safety.safeOp.eq_def,evalOp_unfold,Option.bind,numeric,bop,
        Broadcast.leftIndex,Broadcast.rightIndex,tokenReg,slotReg] using safe
    rw [counter_code,Safety.traceSafeList_cons]
    refine ⟨?_,?_⟩
    · simp [initCounter,Safety.stepSafe,Safety.safeExpr,Safety.safeOp.eq_def]
    · intro t done
      have eq : t=start := Option.some.inj (done.symm.trans initStep)
      subst t
      rw [Safety.traceSafeList_cons]
      refine ⟨loopSafe,?_⟩
      intro stepState doneLoop
      have eq : stepState=mid := Option.some.inj (doneLoop.symm.trans loopStep)
      subst stepState
      rw [Safety.traceSafeList_cons]
      refine ⟨?_,?_⟩
      · simp [applyFlag,Safety.stepSafe,Safety.safeExpr,Safety.safeOp.eq_def]
      · intro _ _
        simp [Safety.traceSafeList]
  · intro dtype shape n hp hv hu ha
    calc
      final.regs dtype shape n=mid.regs dtype shape n := by simp [final,State.setReg,ha]
      _=start.regs dtype shape n := regs dtype shape n hp hv hu
      _=s.regs dtype shape n := by simp [start,seededCounter,State.setReg,hu]


end
end VeriTile.Triton.FP.MoECapacityDrop.OnExt
