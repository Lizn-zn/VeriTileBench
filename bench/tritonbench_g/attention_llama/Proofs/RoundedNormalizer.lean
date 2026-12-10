import bench.tritonbench_g.attention_llama.FPEquiv
import bench.tritonbench_g.attention_llama.Proofs.LegacyFPEquiv
import bench.support.FP.Rounded.ScheduleCongruence
import bench.support.FP.Rounded.StrictLaunches
namespace VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.RoundedFP
open VeriTile Triton FP.Structural RoundedExt Source
noncomputable section
set_option maxHeartbeats 8000000
set_option maxRecDepth 35000
set_option linter.unusedSimpArgs false
abbrev M (r : Rounding) (plans : Plans) := RoundedKernelPair.backend r plans

def normStmt (carry : Bool) : ComputeStmt :=
  let a : Op .real [64] := .reduceSum ⟨1,by decide⟩ Bool.false (.ref .real [64,64] "p")
  let b : Op .real [64] := .ref .real [64] "l_prev"
  .assign .real [64] "l_curr" (.compute (.alg .fp32 (.add .real (.consSame .nil) (if carry then b else a) (if carry then a else b))))

theorem body_split (c : Config) :
    (parts c).body = (parts c).body.take (if c.fp8 then 12 else 10) ++ normStmt Bool.false :: (parts c).body.drop (if c.fp8 then 13 else 11) ∧
    (CarrySource.parts c).body = (parts c).body.take (if c.fp8 then 12 else 10) ++ normStmt Bool.true :: (parts c).body.drop (if c.fp8 then 13 else 11) := by
  cases hf : c.fp8 <;> cases hc : c.causal <;>
    simp [parts,kernel,CarrySource.parts,CarrySource.kernel,hf,hc,TypedSource.half,TypedSource.bytes,FP16._fwd_kernel,UInt8._fwd_kernel,
      TypedSource.carryFirstHalfKernel,TypedSource.carryFirstBytesKernel,FP16._fwd_kernel_carry_firstKernel,UInt8._fwd_kernel_carry_firstKernel,
      ComputeKernel.surfaceBody,Triton.Source.dynamicRange?,Option.map,Option.getD,normStmt]

theorem ext_add_comm (a b : Ext) : a.add b=b.add a := by cases a <;> cases b <;> simp [Ext.add,add_comm]

theorem norm_eq (r : Rounding) (plans : Plans) (s : State Ext) :
    step (M r plans) (normStmt Bool.false) s=step (M r plans) (normStmt Bool.true) s := by
  cases hp : s.regs .real [64,64] "p" <;> cases hl : s.regs .real [64] "l_prev" <;>
    simp [normStmt,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,ComputeDType.eraseDType,hp,hl]
  apply congrArg (s.setReg "l_curr" .real [64])
  funext i
  change (M r plans).binary (some .fp32) .real .add _ _ = (M r plans).binary (some .fp32) .real .add _ _
  change r.apply none (some .fp32) .real (Ext.add _ _) = r.apply none (some .fp32) .real (Ext.add _ _)
  rw [ext_add_comm]
  simp [Broadcast.leftIndex,Broadcast.rightIndex]

theorem norm_safe (r : Rounding) (plans : Plans) (bounds : RegionName→Nat) (s : State Ext) :
    Safety.stepSafe (M r plans) bounds (normStmt Bool.false) s ↔ Safety.stepSafe (M r plans) bounds (normStmt Bool.true) s := by
  simp [normStmt,Safety.stepSafe_unfold,Safety.safeCompute_unfold,Safety.safeExpr_unfold,Safety.safeOp_unfold,and_comm]

theorem body_run (r : Rounding) (plans : Plans) (c : Config) (s : State Ext) :
    run (M r plans) (parts c).body s=run (M r plans) (CarrySource.parts c).body s := by
  rw [(body_split c).1,(body_split c).2,run_append,run_append]
  apply congrArg (fun f => (run (M r plans) ((parts c).body.take (if c.fp8 then 12 else 10)) s).bind f)
  funext t
  simp only [run,norm_eq]

theorem body_safe (r : Rounding) (plans : Plans) (c : Config) (b : RegionName→Nat) (s : State Ext) :
    Safety.traceSafeList (M r plans) b (parts c).body s ↔ Safety.traceSafeList (M r plans) b (CarrySource.parts c).body s := by
  rw [(body_split c).1,(body_split c).2,Safety.traceSafeList_append,Safety.traceSafeList_append]
  refine and_congr Iff.rfl ?_
  apply forall_congr'
  intro t
  apply imp_congr_right
  intro _
  rw [Safety.traceSafeList_unfold,Safety.traceSafeList_unfold]
  simp only [norm_eq,norm_safe]
#axiomsClean body_run
#axiomsClean body_safe
end
end VeriTile.Bench.Repairs.AttentionLlamaScalarABIChecked.RoundedFP
