import bench.tritonbench_g.fast_ce_loss.Proofs.KernelBackward
import VeriTile.Triton.Float.StructuralSafety

/-! Actual chunked forward execution and access safety for a positive reduction width, plus the zero-axis failure. -/

namespace VeriTile.Bench.Repairs.FastCeLoss.ActualChunked
open VeriTile.Triton FP.Structural KernelSource KernelModel KernelExecution
noncomputable section
set_option maxHeartbeats 16000000
set_option maxRecDepth 30000
set_option maxErrors 8
set_option linter.unusedSimpArgs false
variable {α : Type} [Inhabited α]

/-- The chunked source accesses its tile and LSE; only chunk zero accesses
loss or the nonignored target gather. -/
theorem chunked_safe (M : Algebra α) (bounds : RegionName → Nat) (p : Parameters)
    (initial : State α) (positive : 0 < p.block)
    (labelBound : initial.pids 0 < bounds p.labels.cast)
    (logitsBound : ∀ lane : Fin p.block, initial.pids 1*p.block+lane.val < p.vocab →
      initial.pids 0*p.logitsStride+(initial.pids 1*p.block+lane.val) < bounds p.logits)
    (gatherBound : initial.pids 1=0 → label p initial ≠ -100 →
      initial.pids 0*p.logitsStride+(label p initial).toNat < bounds p.logits)
    (lossBound : initial.pids 1=0 → initial.pids 0 < bounds p.loss)
    (lseBound : initial.pids 0*p.chunks+initial.pids 1 < bounds p.lse) :
    TraceSafe (M) bounds (chunked p) initial := by
  classical
  cases hc : p.hasSoftcap <;> cases hs : p.hasScaling
  all_goals
    by_cases first : initial.pids 1=0
    all_goals
      by_cases ignored : label p initial = -100
      all_goals
        have readIgnored := ignored
        simp only [label,Region.cast] at readIgnored
        simp [TraceSafe,chunked,TypedSource._chunked_cross_entropy_forwardKernel,hc,hs,ComputeKernel.surfaceBody,
          Safety.traceSafeList_unfold,Safety.stepSafe_unfold,Safety.safeExpr_unfold,
          Safety.safeCompute_unfold,Safety.safeOp_unfold,Safety.safeAddress_unfold,
          Safety.safeMask_unfold,Safety.addressSafe_unfold,Safety.maskActive_unfold,
          run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
          ComputeDType.eraseDType,
          numeric,natLt,numericLt,numericLe,numericEq,bop,ofFloat,toFloat,Region.cast,
          State.setReg,FP.Structural.store,TileShape.axisDim,positive,Function.comp_def,
          readIgnored,labelBound,lseBound,logitsBound,ignored,first,lossBound,gatherBound]

        try simp only [first,Nat.zero_mul,Nat.zero_add,Nat.add_zero] at logitsBound lseBound
        first
        | exact ⟨labelBound,logitsBound⟩
        | exact ⟨labelBound,logitsBound,lseBound⟩
        | exact ⟨labelBound,logitsBound,gatherBound first ignored,lseBound⟩

theorem chunked_complete (M : Algebra α) (p : Parameters) (initial : State α)
    (positive : 0 < p.block) :
    ∃ final, FP.Structural.exec M (chunked p) initial=some final ∧
      ∀ r o,(initial.pids 1=0 → r≠p.loss ∨ o≠initial.pids 0) → (r≠p.lse ∨ o≠initial.pids 0*p.chunks+initial.pids 1) → final.mem r o=initial.mem r o := by
  classical
  cases hc : p.hasSoftcap <;> cases hs : p.hasScaling
  all_goals
    by_cases first : initial.pids 1=0
    all_goals
      by_cases ignored : label p initial = -100
      all_goals
        have readIgnored := ignored
        simp only [label,Region.cast] at readIgnored
        refine ⟨?_,?_,?_⟩
        rotate_left
        · simp [FP.Structural.exec,chunked,TypedSource._chunked_cross_entropy_forwardKernel,hc,hs,ComputeKernel.surfaceBody,
            run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
            ComputeDType.eraseDType,
            numeric,natLt,numericLt,numericLe,numericEq,bop,ofFloat,toFloat,Region.cast,
            State.setReg,FP.Structural.store,TileShape.axisDim,positive,Function.comp_def,
            first,readIgnored]
          rfl
        · intro r o hm hl
          have missLSE : ¬(r=p.lse ∧ o=initial.pids 0*p.chunks+initial.pids 1) := by tauto
          simp only [State.write]
          first
          | have hl0 : ¬(r=(⟨p.lse.name⟩:RegionName) ∧ o=initial.pids 0*p.chunks) := by
              simpa only [first,Nat.add_zero] using missLSE
            have hLoss : ¬(r=(⟨p.loss.name⟩:RegionName) ∧ o=initial.pids 0) := by
              have := hm first
              tauto
            rw [if_neg hl0,if_neg hLoss]
          | rw [if_neg (show ¬(r=(⟨p.lse.name⟩:RegionName) ∧ o=initial.pids 0*p.chunks+initial.pids 1) from missLSE)]

/-- The actual Structural source has a nonempty-axis check at reduceMax. -/
theorem chunked_empty (M : Algebra α) (p : Parameters) (empty : p.block=0) (s : State α) :
    FP.Structural.exec M (chunked p) s = none := by
  classical
  cases hc : p.hasSoftcap <;> cases hs : p.hasScaling
  all_goals simp [FP.Structural.exec,chunked,TypedSource._chunked_cross_entropy_forwardKernel,hc,hs,ComputeKernel.surfaceBody,
    run,step,evalExpr,evalComputeOp,evalOp_unfold,Option.bind,
    ComputeDType.eraseDType,numeric,natLt,numericLt,numericLe,numericEq,bop,ofFloat,toFloat,Region.cast,
    State.setReg,FP.Structural.store,TileShape.axisDim,empty,Function.comp_def]

#axiomsClean chunked_empty
#axiomsClean chunked_complete
#axiomsClean chunked_safe
end
end VeriTile.Bench.Repairs.FastCeLoss.ActualChunked
