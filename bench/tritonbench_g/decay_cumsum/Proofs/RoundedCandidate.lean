import bench.tritonbench_g.decay_cumsum.FPEquiv
import bench.tritonbench_g.decay_cumsum.Proofs.LegacyFPEquiv
import bench.tritonbench_g.decay_cumsum.Proofs.IOResults
import bench.tritonbench_g.decay_cumsum.Proofs.IOSafety
namespace VeriTile.Bench.Repairs.DecayCumsum.RoundedFP
open VeriTile Triton FP.Structural FP.ProfiledRewrite RoundedExt
open FPProgram FPOps FPPrefix
noncomputable section
set_option maxHeartbeats 10000000
set_option maxRecDepth 30000
set_option linter.unusedSimpArgs false

private def candidateMask (h : Call) : ComputeStmt :=
  .assign .bool [h.BK] "mask" (.alg (.lt .int .scalarR
    (.add .int .scalarL (.mul .int .nil (.castNatToInt (.constNat h.BK)) (.ref .int [] "i_k"))
      (.castNatToInt (.arange h.BK))) (.castNatToInt (.constNat h.width))))

private def candidatePrefix (kind : Kind) (h : Call) (p : Phase) : List ComputeStmt :=
  match kind with
  | .forward => ids ++ [pcode h "p_g" (forwardPointer h p "g"),pcode h "p_go" (forwardPointer h p "go"),
      zeroCode h.BK "cum_decay",candidateMask h]
  | .prepare => ids ++ [pcode h "p_q" (forwardPointer h p "q"),pcode h "p_g" (forwardPointer h p "g"),
      pcode h "p_k" (forwardPointer h p "k"),pcode h "p_qg" (forwardPointer h p "qg"),
      pcode h "p_kg" (forwardPointer h p "kg"),candidateMask h,
      .assign .real [h.BK] "last_decay" (.compute (.load .fp32 (.region "g" (lastOffset h p)) .none))]
  | .backward => ids ++ [pcode h "p_q" (backwardPointer h p "q"),pcode h "p_k" (backwardPointer h p "k"),
      pcode h "p_g" (backwardPointer h p "g"),pcode h "p_dg" (backwardPointer h p "dg"),
      pcode h "p_dq_inner" (backwardPointer h p "dqi"),pcode h "p_dk_inner" (backwardPointer h p "dki"),
      pcode h "p_dq_inter" (backwardPointer h p "dqo"),pcode h "p_dk_inter" (backwardPointer h p "dko"),
      zeroCode h.BK "cum_grad_dg",candidateMask h,zeroCode h.BK "last_g"]

private theorem candidate_body (kind : Kind) (h : Call) (p : Phase) (scale : ℝ) :
    (Kernels.indexCommuted kind h p scale).surfaceBody = candidatePrefix kind h p ++ [loopCode kind h p scale] := by
  cases kind <;> rfl

private theorem mask_step {α : Type} [Inhabited α] (A : Algebra α) (h : Call) (s : State α) :
    step A (maskCode h) s=step A (candidateMask h) s := by
  cases hv : s.regs .int [] "i_k" <;>
    simp [maskCode,candidateMask,featureOp,step,evalExpr,evalOp_unfold,Option.bind,numeric,
      integralMod,bop,natLt,numericLt,numericEq,Int.mul_comm,hv]
  congr 1
  funext j
  simp [FP.Structural.bop,Broadcast.leftIndex,Broadcast.rightIndex,Int.mul_comm]

private theorem mask_safe {α : Type} [Inhabited α] (A : Algebra α) (h : Call)
    (bounds : RegionBounds) (s : State α) :
    Safety.stepSafe A bounds (maskCode h) s ↔ Safety.stepSafe A bounds (candidateMask h) s := by
  simp [maskCode,candidateMask,featureOp,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
    Safety.safeOp_unfold,Safety.safeAddress_unfold]

theorem same_execution {α : Type} [Inhabited α] (A : Algebra α)
    (kind : Kind) (h : Call) (p : Phase) (scale : ℝ) (s : State α) :
    exec A (Kernels.source kind h p scale) s=exec A (Kernels.indexCommuted kind h p scale) s := by
  change run A (Kernels.source kind h p scale).surfaceBody s=run A (Kernels.indexCommuted kind h p scale).surfaceBody s
  rw [source_body,candidate_body,source_init,run_append,run_append]
  congr 1
  cases kind <;> simp only [prefixSource,candidatePrefix,List.append_assoc,run_append,run,mask_step]

theorem same_safety {α : Type} [Inhabited α] (A : Algebra α)
    (kind : Kind) (h : Call) (p : Phase) (scale : ℝ) (bounds : RegionBounds) (s : State α) :
    TraceSafe A bounds (Kernels.source kind h p scale) s ↔ TraceSafe A bounds (Kernels.indexCommuted kind h p scale) s := by
  change Safety.traceSafeList A bounds (Kernels.source kind h p scale).surfaceBody s ↔ Safety.traceSafeList A bounds (Kernels.indexCommuted kind h p scale).surfaceBody s
  rw [source_body,candidate_body,source_init]
  cases kind <;> simp only [prefixSource,candidatePrefix,List.append_assoc,Safety.traceSafeList_append,
    Safety.traceSafeList_cons,mask_safe,run_append,run,mask_step]

#axiomsClean same_execution
#axiomsClean same_safety
end
end VeriTile.Bench.Repairs.DecayCumsum.RoundedFP
