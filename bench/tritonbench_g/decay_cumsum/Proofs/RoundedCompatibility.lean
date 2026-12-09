import bench.tritonbench_g.decay_cumsum.FPEquiv
import bench.tritonbench_g.decay_cumsum.Proofs.LegacyFPEquiv
import bench.tritonbench_g.decay_cumsum.Proofs.IOResults
import bench.tritonbench_g.decay_cumsum.Proofs.IOSafety
import bench.support.FP.Rounded.BackendCongruence
namespace VeriTile.Bench.Repairs.DecayCumsum.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open FPProgram FPOps FPPrefix
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

/-- Actual statement agreement must include its safety obligation as well as execution. -/
private def StmtAgree (A B : Algebra Ext) (st : ComputeStmt) : Prop :=
  ∀ s,step A st s=step B st s ∧
    ∀ bounds,Safety.stepSafe A bounds st s ↔ Safety.stepSafe B bounds st s

private theorem list_compat (A B : Algebra Ext) (code : List ComputeStmt)
    (h : ∀ st ∈ code, StmtAgree A B st) (s : State Ext) :
    run A code s=run B code s ∧
      ∀ bounds,Safety.traceSafeList A bounds code s ↔ Safety.traceSafeList B bounds code s := by
  induction code generalizing s with
  | nil=> exact ⟨by simp [run],fun _=>by simp [Safety.traceSafeList_unfold]⟩
  | cons st code ih =>
    have hs:=h st (by simp) s
    have rest : ∀ x∈code,StmtAgree A B x := fun x hx=>h x (by simp [hx])
    constructor
    · rw [run,run,hs.1]
      congr 1
      funext t
      exact (ih rest t).1
    · intro bounds
      rw [Safety.traceSafeList_cons,Safety.traceSafeList_cons,hs.1,hs.2 bounds]
      exact and_congr Iff.rfl (forall_congr' fun t=>imp_congr_right fun _=>(ih rest t).2 bounds)

macro "agree_stmt" : tactic => `(tactic|
  (intro s
   constructor
   · simp (config := {maxSteps:=500000}) [step,run,store,evalExpr,evalComputeOp,evalOp_unfold,
       Option.bind,ComputeDType.eraseDType,numeric,integralMod,bop,natLt,numericLt,numericEq,
       Region.cast,engine,Algebra.withDefaultPrecision,resolvePrecision,Rounding.round_none_zero]
   · intro bounds
     simp (config := {maxSteps:=500000}) [Safety.stepSafe_unfold,Safety.traceSafeList_cons,Safety.safeAlg_unfold,
       Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
       Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
       Safety.maskActive_unfold,Safety.precisionContext,step,run,store,evalExpr,evalComputeOp,evalOp_unfold,
       Option.bind,ComputeDType.eraseDType,numeric,integralMod,bop,natLt,numericLt,numericEq,
       Region.cast,engine,Algebra.withDefaultPrecision,resolvePrecision,Rounding.round_none_zero]))

private theorem prefix_compat (r : Rounding) (plans : Plans) (kind : Kind) (h : Call) (p : Phase)
    (scale : ℝ) : ∀ st ∈ initCode kind h p scale, StmtAgree (model r plans) (engine (model r plans)) st := by
  rw [source_init]
  cases kind <;> simp only [prefixSource,ids,List.cons_append,List.nil_append,List.mem_cons,List.not_mem_nil,or_false]
  all_goals
    intro st hst
    rcases hst with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
    all_goals try simp only [pcode,headOp,featureOp,chunkOp,lastOp,forwardPointer,lastOffset,backwardPointer,zeroCode,maskCode]
    all_goals agree_stmt

private theorem body_compat (r : Rounding) (plans : Plans) (kind : Kind) (h : Call) (p : Phase)
    (scale : ℝ) : ∀ st ∈ loopBody kind h p scale, StmtAgree (model r plans) (engine (model r plans)) st := by
  cases kind
  · rw [forward_body]
    simp only [forwardBody,gateLoadCode,List.cons_append,List.nil_append,List.mem_cons,List.not_mem_nil,or_false]
    intro st hst
    rcases hst with rfl|rfl|rfl|rfl|rfl|rfl
    all_goals try simp only [dataLoadCode,assign32,fwdOp,storeCode,advanceCode,refOp,pointerOp,maskOp]
    all_goals agree_stmt
  · rw [prepare_body]
    simp only [prepareBody,gateLoadCode,List.cons_append,List.nil_append,List.mem_cons,List.not_mem_nil,or_false]
    intro st hst
    rcases hst with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
    all_goals try simp only [dataLoadCode,assign32,prepareQOp,differenceGatedOp,storeCode,advanceCode,refOp,pointerOp,maskOp]
    all_goals agree_stmt
  · rw [backward_body]
    simp only [backwardBody,backwardArithmetic,gateLoadCode,List.cons_append,List.nil_append,List.mem_cons,List.not_mem_nil,or_false]
    intro st hst
    rcases hst with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
    all_goals try simp only [reverseIndex,lastGate,dataLoadCode,assign32,gatedOp,differenceGatedOp,addOp,directStoreCode,
      gradientOp,storeCode,retreatCode,refOp,pointerOp,maskOp]
    all_goals agree_stmt

theorem prefix_compatible (r : Rounding) (plans : Plans) (kind : Kind) (h : Call) (p : Phase)
    (scale : ℝ) (s : State Ext) :
    run (model r plans) (initCode kind h p scale) s =
    run (engine (model r plans)) (initCode kind h p scale) s ∧
    ∀ bounds,Safety.traceSafeList (model r plans) bounds (initCode kind h p scale) s ↔
      Safety.traceSafeList (engine (model r plans)) bounds (initCode kind h p scale) s :=
  list_compat _ _ _ (prefix_compat r plans kind h p scale) s

theorem loop_compatible (r : Rounding) (plans : Plans) (kind : Kind) (h : Call) (p : Phase)
    (scale : ℝ) (s : State Ext) :
    run (model r plans) (loopBody kind h p scale) s =
    run (engine (model r plans)) (loopBody kind h p scale) s ∧
    ∀ bounds,Safety.traceSafeList (model r plans) bounds (loopBody kind h p scale) s ↔
     Safety.traceSafeList (engine (model r plans)) bounds (loopBody kind h p scale) s :=
  list_compat _ _ _ (body_compat r plans kind h p scale) s

#axiomsClean prefix_compatible
#axiomsClean loop_compatible
end
end VeriTile.Bench.Repairs.DecayCumsum.RoundedFP
