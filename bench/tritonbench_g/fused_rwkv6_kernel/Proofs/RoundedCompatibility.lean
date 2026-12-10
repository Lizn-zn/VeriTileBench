import bench.tritonbench_g.fused_rwkv6_kernel.FPEquiv
import bench.tritonbench_g.fused_rwkv6_kernel.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.BackendCongruence
namespace VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt FusedRwkv6Kernel
open Source
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

abbrev model (r : Rounding) (plans : RoundedExt.Plans) := FP.ScalarReduction.algebra (algebraOf r plans) plans.sums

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

macro "rwkv_agree_stmt" : tactic => `(tactic|
  (intro s
   constructor
   · simp (config := {maxSteps:=500000}) [FP.Structural.step,run,store,evalExpr,evalComputeOp,evalOp_unfold,
       Option.bind,ComputeDType.eraseDType,numeric,integralMod,bop,natLt,numericLt,numericEq,
       evalOffsets,boundaryZero,TileShape.axisDim,Region.cast,engine,Algebra.withDefaultPrecision,resolvePrecision,Rounding.round_none_zero]
   · intro bounds
     simp (config := {maxSteps:=500000}) [Safety.stepSafe_unfold,Safety.traceSafeList_cons,Safety.safeAlg_unfold,
       Safety.safeExpr_unfold,Safety.safeCompute_unfold,Safety.safeOp_unfold,
       Safety.safeAddress_unfold,Safety.safeMask_unfold,Safety.addressSafe_unfold,
       Safety.maskActive_unfold,Safety.precisionContext,FP.Structural.step,run,store,evalExpr,evalComputeOp,evalOp_unfold,
       Option.bind,ComputeDType.eraseDType,numeric,integralMod,bop,natLt,numericLt,numericEq,
       evalOffsets,boundaryZero,TileShape.axisDim,Region.cast,engine,Algebra.withDefaultPrecision,resolvePrecision,Rounding.round_none_zero]))


private theorem entry_agree (r : Rounding) (plans : RoundedExt.Plans) (c : Shape) :
    ∀ st ∈ (parts c).before, StmtAgree (model r plans) (engine (model r plans)) st := by
  cases hr : c.reverse <;> cases hi : c.initial
  all_goals simp only [parts,kernel,fused_recurrent_rwkv6_fwd_kernel,ComputeKernel.surfaceBody,
    Triton.Source.dynamicRange?,Option.map,Option.getD,ComputeDType.eraseDType,hr,hi,
    List.mem_cons,List.not_mem_nil,or_false,Bool.false_eq_true,if_false,if_true]
  all_goals
    intro st hst
    rcases hst with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
    all_goals rwkv_agree_stmt

theorem entry_compatible (r : Rounding) (plans : RoundedExt.Plans) (c : Shape) (s : State Ext) :
    run (model r plans) (parts c).before s=run (engine (model r plans)) (parts c).before s ∧
    ∀ bounds, Safety.traceSafeList (model r plans) bounds (parts c).before s ↔
      Safety.traceSafeList (engine (model r plans)) bounds (parts c).before s :=
  list_compat _ _ _ (entry_agree r plans c) s

#axiomsClean entry_compatible

private theorem body_agree (r : Rounding) (plans : RoundedExt.Plans) (c : Shape) :
    ∀ st ∈ (parts c).body, StmtAgree (model r plans) (engine (model r plans)) st := by
  cases hr : c.reverse
  all_goals simp only [parts,kernel,fused_recurrent_rwkv6_fwd_kernel,ComputeKernel.surfaceBody,
    Triton.Source.dynamicRange?,Option.map,Option.getD,ComputeDType.eraseDType,hr,
    List.mem_cons,List.not_mem_nil,or_false,Bool.false_eq_true,if_false,if_true]
  all_goals
    intro st hst
    rcases hst with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
    all_goals rwkv_agree_stmt

theorem body_compatible (r : Rounding) (plans : RoundedExt.Plans) (c : Shape) (s : State Ext) :
    run (model r plans) (parts c).body s=run (engine (model r plans)) (parts c).body s ∧
    ∀ bounds, Safety.traceSafeList (model r plans) bounds (parts c).body s ↔
      Safety.traceSafeList (engine (model r plans)) bounds (parts c).body s :=
  list_compat _ _ _ (body_agree r plans c) s

#axiomsClean body_compatible

private theorem finish_agree (r : Rounding) (plans : RoundedExt.Plans) (c : Shape) :
    ∀ st ∈ (parts c).after, StmtAgree (model r plans) (engine (model r plans)) st := by
  cases hf : c.final
  all_goals simp only [parts,kernel,fused_recurrent_rwkv6_fwd_kernel,ComputeKernel.surfaceBody,
    Triton.Source.dynamicRange?,Option.map,Option.getD,ComputeDType.eraseDType,hf,
    List.mem_cons,List.not_mem_nil,or_false,Bool.false_eq_true,if_false,if_true]
  all_goals
    intro st hst
    rcases hst with rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl|rfl
    all_goals rwkv_agree_stmt

theorem finish_compatible (r : Rounding) (plans : RoundedExt.Plans) (c : Shape) (s : State Ext) :
    run (model r plans) (parts c).after s=run (engine (model r plans)) (parts c).after s ∧
    ∀ bounds, Safety.traceSafeList (model r plans) bounds (parts c).after s ↔
      Safety.traceSafeList (engine (model r plans)) bounds (parts c).after s :=
  list_compat _ _ _ (finish_agree r plans c) s

#axiomsClean finish_compatible
end
end VeriTile.Bench.Repairs.FusedRwkv6KernelScalarABIChecked.RoundedFP
